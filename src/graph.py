import numpy as np
import config as cfg
import toolbox as tb
import copy
import os
import torch
from torch_geometric.data import Data


def graph(PTH_DATA, PTH_MESH, PTH_GRAPH, PTH_INDEX, maxnum):
    path_json    = [f for f in os.listdir(PTH_DATA)][:maxnum]
    data_objects = []
    mesh         = tb.read_Json(PTH_MESH)
    graph        = tb.read_Json(PTH_GRAPH)
    index        = tb.read_csv(PTH_INDEX)
    "個体数分のfor文でjsonからpygのオブジェクトに変換する操作----------------"
    for i,path in enumerate(path_json):
        node_np,_       = np.array(mesh['Node'])[:,:2],np.array(mesh['Element']) 
        io              = tb.read_Json(os.path.join(PTH_DATA, path))
        material        = [elem[0] for elem in io['Element']]
        value_a         = [nod[3] for nod in io['Node']]
        node            = copy.deepcopy(graph['nodes'])
        receivers       = graph['receivers']
        senders         = graph['senders']
        pos_list        = node_np
        list_iron       = []
        "ノードへの材料番号割り当て操作----------------"
        node_onehot5, _, list_iron = build_node_onehot5_from_ragged(
            index_list=index,                 # ← いまのラグ配列
            material_elem=material,           # ← 要素ごとの基底材料ID (0/1/2)
        )
        nodes_base = np.asarray(node,dtype=np.float32)[:, 0, :]  
        x_np = np.hstack([nodes_base, node_onehot5.astype(np.float32)]) 
        "torchのtensorに変換する操作------------------"
        x          = torch.from_numpy(x_np)
        y          = torch.tensor(value_a, dtype=torch.float)             
        edge_index = torch.tensor([senders,receivers],dtype=torch.long)
        pos        = torch.tensor(pos_list,dtype=torch.float)
        pos        = pos.squeeze(1)
        # min-max正規化
        x_min             = x.min(dim=0, keepdim=True).values
        x_max             = x.max(dim=0, keepdim=True).values
        denom             = x_max - x_min
        denom[denom == 0] = 1.0
        x_normed          = (x - x_min) / denom
        "pygのdataに変換する操作-----------------------"
        data                 = Data(x=x_normed, edge_index=edge_index, y=y, pos = pos)
        data.individual_id   = path
        data.iron_node_index = list_iron
        data_objects.append(data)
    return data_objects

def build_node_onehot5_from_ragged(index_list, material_elem):
    IRON, AIR, COIL = cfg.ID_IRON, cfg.ID_AIR, cfg.ID_COIL
    CLASS_LEN = 5

    N = len(index_list)

    lengths            = np.fromiter((len(lst) for lst in index_list), count=N, dtype=np.int64)
    rows               = np.repeat(np.arange(N, dtype=np.int64), lengths)
    cols               = np.concatenate(index_list).astype(np.int64, copy=False)
    material_elem      = np.asarray(material_elem)
    base_ids           = material_elem[cols].astype(np.int64)
    node_base_presence = np.zeros((N, 3), dtype=np.int8)
    np.maximum.at(node_base_presence, (rows, base_ids), 1) #iron,air,coilのone-hot
    b_iron       = node_base_presence[:, 0]
    b_air        = node_base_presence[:, 1]
    b_coil       = node_base_presence[:, 2]
    code3        = (b_iron << 0) + (b_air << 1) + (b_coil << 2) #3bitフラグ
    lut          = np.full(8, -1, dtype = np.int8) #lutはlook up tableの意らしい.3bitフラグから5次元のone-hotへの対応表．
    lut[1]       = 0; lut[2] = 1; lut[4] = 2; lut[3] = 3; lut[6] = 4
    class_id     = lut[code3]
    node_onehot5 = np.zeros((N, CLASS_LEN), dtype = np.int8)
    node_onehot5[np.arange(N), class_id.astype(np.int64)] = 1
    list_iron    = np.flatnonzero(class_id == 0).tolist()

    return node_onehot5, class_id, list_iron