import json
import csv
import time
import pprint
import copy
import os
import random
import torch
import numpy as np
import toolbox as tb
from torch_geometric.data import Data

def get_node_material_from_elements(material_list_with_nodei):
    unique = set(material_list_with_nodei)
    if unique == {0}:
        return [1,0,0,0,0]
    elif unique == {1}:
        return [0,1,0,0,0]
    elif unique == {2}:
        return [0,0,1,0,0]
    elif unique == {0,1}:
        return [0,0,0,1,0]
    elif unique == {1,2}:
        return [0,0,0,0,1]
    else:
        print("未知の材料番号です")
        exit(1)

def json_to_data(max_num,element_index_path,directory,template_path,total_element_num,total_node_num):
    element_index = tb.read_csv(element_index_path)

    file_list = [f for f in os.listdir(directory)]
    json_paths = [f for f in file_list[:max_num]]  
    data_list = []

    print("data loading...")
    start = time.time()
    coutn = 0

    sample_data = 0
    for i,path in enumerate(json_paths):
        coordinate_dict = {}
        print(f"{coutn} loading...")
        start = time.time()
        data_template_copy = tb.read_Json(template_path)
        #data_template_copy = copy.deepcopy(data_template)
        end1 = time.time()

        data = tb.read_Json(os.path.join(directory, path))
        end2 = time.time()

        material_list = [data['Element'][i][0] for i in range(total_element_num)]
        A_list        = [data['Node'][i][3] for i in range(total_node_num)]
        node     = data_template_copy['nodes']
        receivers= data_template_copy['receivers']
        senders  = data_template_copy['senders']

        listpos = copy.deepcopy(node)

        end3 = time.time()


        coutn += 1
        #nodeに材料情報を与える
        end4 = time.time()

        iron_node_list = []

        for i in range(total_node_num):
            material_list_with_nodei = []
            for j in range(len(element_index[i])):
                material_list_with_nodei.append(material_list[element_index[i][j]])
            
            material_tmp_list = get_node_material_from_elements(material_list_with_nodei) 
            if material_tmp_list == [1, 0, 0, 0, 0]:
                iron_node_list.append(i)
            node[i].append(material_tmp_list)
            node[i].append(A_list[i])
            node[i] = tb.flatten_list(node[i])
            coordinate_dict[i] = tuple(node[i][:2]) 
        end5 = time.time()

        x = torch.tensor(node, dtype=torch.float)
        pos = torch.tensor(listpos,dtype=torch.float)
        pos = pos.squeeze(1)
        #iron_node_index = torch.tensor(iron_node_list,dtype=torch.int)

        edge_index = torch.tensor([senders,receivers],dtype=torch.long)

        x_to_norm = x[:, :7]   # 正規化する部分
        y_no_norm = x[:, 7:]   # 正規化しない部分

        # min-max正規化
        x_min = x_to_norm.min(dim=0, keepdim=True).values
        x_max = x_to_norm.max(dim=0, keepdim=True).values

        # ゼロ除算を防ぐ（同じ値が並んでる場合）
        denom = x_max - x_min
        denom[denom == 0] = 1.0

        x_normed = (x_to_norm - x_min) / denom

        D = Data(x=x_normed, edge_index=edge_index, y=y_no_norm, pos = pos)
        sample_data       = D
        D.individual_id   = path
        D.iron_node_index = iron_node_list
        #print(f"x : {D.x.device} e : {D.edge_index.device} y : {D.y.device} pos : {D.pos.device} id : ")
        #print(D.iron_node_index)
        data_list.append(D)
        end6 = time.time()

    end7 = time.time()

    return data_list,sample_data
