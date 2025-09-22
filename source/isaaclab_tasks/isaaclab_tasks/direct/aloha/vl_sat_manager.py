import torch
import math
import random
import json
import numpy as np
from collections import defaultdict
from tabulate import tabulate
import importlib.util

import os
import json
import argparse
from tqdm import tqdm
from itertools import permutations
import numpy as np
import torch
from pytorch3d.renderer import look_at_view_transform, FoVOrthographicCameras
import networkx as nx
import gzip
import pickle
from .src.utils.config import Config
from .src.model.model import MMGNet
from .src.utils import op_utils
from itertools import product
# import open3d as o3d
from collections import Counter
import random
import itertools


class VLSAT_Predictor:
    
    def __init__(self, config_path, model_path, rel_list_path, device="cuda"):
        """
        Initializes the VL-SAT model by loading the trained checkpoint.
        """
        print(f"Loading VL-SAT model from {model_path}...")
        
        # --- This logic is ported from vl_sat_inference.py ---
        
        self.config = Config(config_path)
        self.config.exp = model_path
        self.config.MODE = "eval"
        self.padding = 0.2
        self.model = MMGNet(self.config)
        
        # set device and move model there
        if torch.cuda.is_available() and len(self.config.GPU) > 0:
            self.config.DEVICE = torch.device("cuda")
        else:
            self.config.DEVICE = torch.device("cpu")
            
        self.model.load(best=True)
        
        # IMPORTANT: move the model to device AFTER loading weights
        try:
            self.model.model.to(self.config.DEVICE)
        except Exception as e:
            print("Warning: failed to move model to device:", e)
            
        self.model.model.eval()
        
        # Load relationship names and check the file start
        with open(rel_list_path, "r") as f:
            self.relationships_list = [line.strip() for line in f.readlines() if line.strip()!='']

        self.rel_id_to_rel_name = {i: name for i, name in enumerate(self.relationships_list)}
        print(self.rel_id_to_rel_name)

    def zero_mean(self, point):
        mean = torch.mean(point, dim=0)
        point -= mean.unsqueeze(0)
        return point

    def preprocess_poinclouds(self, points, num_points):
        assert len(points) > 1, "Number of objects should be at least 2"
        edge_indices = list(product(list(range(len(points))), list(range(len(points)))))
        edge_indices = [i for i in edge_indices if i[0]!=i[1]]

        num_objects = len(points)
        dim_point = points[0].shape[-1]

        instances_box = dict()
        
        obj_points = torch.zeros([num_objects, num_points, dim_point])
        descriptor = torch.zeros([num_objects, 11])

        obj_2d_feats = torch.zeros(num_objects, 512, dtype=torch.float32)


        for i, pcd in enumerate(points):
            # print(f"DEBUG: i: {i}, type: {type(i)}, pcd type: {type(pcd)}, pcd shape: {pcd.shape}, num_points: {num_points}")
            # get node point
            pcd = pcd.float()  # ensure tensor is float

            min_box = torch.min(pcd, dim=0).values - self.padding
            max_box = torch.max(pcd, dim=0).values + self.padding
            instances_box[i] = (min_box, max_box)

            # sample points
            choice = torch.randint(0, len(pcd), (num_points,), dtype=torch.long)
            pcd = pcd[choice, :]

            descriptor[i] = op_utils.gen_descriptor(pcd)
            pcd = self.zero_mean(pcd)
            obj_points[i] = pcd

        edge_indices = torch.tensor(edge_indices, dtype=torch.long).permute(1, 0)    
        obj_points = obj_points.permute(0, 2, 1)
        batch_ids = torch.zeros((num_objects, 1))
        return obj_points, obj_2d_feats, edge_indices, descriptor, batch_ids
    
    def predict_relations(self, obj_points, obj_2d_feats, edge_indices, descriptor, batch_ids):
        obj_points = obj_points.to(self.config.DEVICE)
        obj_2d_feats = obj_2d_feats.to(self.config.DEVICE)
        edge_indices = edge_indices.to(self.config.DEVICE)
        descriptor = descriptor.to(self.config.DEVICE)
        batch_ids = batch_ids.to(self.config.DEVICE)
        
        with torch.no_grad():
            rel_cls_3d = self.model.model(
                obj_points, obj_2d_feats, edge_indices, descriptor, batch_ids=batch_ids
            )
        return rel_cls_3d

    def save_relations(self, tracking_ids, timestamps, class_names, predicted_relations, edge_indices):
        saved_relations = []
        for k in range(predicted_relations.shape[0]):
            idx_1 = edge_indices[0][k].item()
            idx_2 = edge_indices[1][k].item()

            id_1 = tracking_ids[idx_1]
            id_2 = tracking_ids[idx_2]

            timestamp_1 = timestamps[idx_1]
            timestamp_2 = timestamps[idx_2]

            class_name_1 = class_names[idx_1]
            class_name_2 = class_names[idx_2]

            rel_id = torch.argmax(predicted_relations, dim=1)[k].item()
            rel_name = self.rel_id_to_rel_name[rel_id]

            rel_dict = {
                "id_1": id_1,
                #"timestamp_1": timestamp_1,
                "class_name_1": class_name_1,
                "rel_name": rel_name,
                "id_2": id_2,
                #"timestamp_2": timestamp_2,
                "class_name_2": class_name_2,
                "rel_id": rel_id,
                
            }
            saved_relations.append(rel_dict)

        return saved_relations



# model_path="/workspace/isaaclab/3dssg_best_ckpt"
# config_path="source/isaaclab_tasks/isaaclab_tasks/direct/aloha/config/mmgnet.json"
# rel_list_path="/workspace/isaaclab/source/isaaclab_tasks/isaaclab_tasks/direct/aloha/data/3DSSG_subset/relations.txt"

# # Initialize VL-SAT model (should be done once, consider moving to __init__)
# vlsat_predictor = VLSAT_Predictor(config_path=config_path, model_path=model_path, rel_list_path=rel_list_path)