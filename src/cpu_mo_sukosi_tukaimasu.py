import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from torch_geometric.nn import GCNConv, global_mean_pool
from omegaconf import DictConfig

import json
import csv
import time
import pprint
import copy
import os
import random
import numpy as np
import toolbox as tb
import data_loader as dl
#import cal_loss_wrapper as cl
from cal_physics_loss import PhysicsLossFunction
from multiscale_operator.operators.gnn_perceiver import GraphPeceiverOperator

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# 使用例
element_index_path = './element_index.csv'
template_path = "./processed_data/gen_100ind_190_mesh_A_Bx_By_processed.json"

directory = '../../FEM_WorkPlace/0623/ind'
#directory = '../../FEM_workplace/0627/ind'
#directory = '../../FEM_workplace/0816_v2/ind'
directory = '../../FEM_workplace/0812/ind'
#directory = './ind'
print(f"data dir @{directory}")

total_element_num = 2020
total_node_num    = 1070

A_scaling_factor = 1e+6

# iron_num    = 0
# air_num     = 1
# coil_num    = 2

# エポック数
max_workers = 2
num_epochs  = 200
max_num     = 60000

data_list,sample_data = dl.json_to_data(max_num,element_index_path,directory,template_path,total_element_num,total_node_num)
train_indices, test_indices = train_test_split(range(len(data_list)), test_size=0.2, random_state=seed)

# 訓練データとテストデータの作成
train_data_list = [data_list[i] for i in train_indices]
test_data_list  = [data_list[i] for i in test_indices]

train_loader = DataLoader(train_data_list,batch_size=32,shuffle = True)
test_loader  = DataLoader(test_data_list,batch_size =32,shuffle = False)

test_list = [1]

for varepsilon in test_list:
    print(f"---e = {varepsilon}----------------------------------")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("------------------------------------------------------")
    print(f"device : {device}")
    print("------------------------------------------------------")
    # モデルの初期化
    # model_name = "APredictorNet"
    # model = MODEL_DICT[model_name]().to(device)
    dictcfg = {
        'mlp_hidden_layer':3,
        'num_message_passing':5,
    }
    cfg = DictConfig(dictcfg)  
    model = GraphPeceiverOperator(cfg)
    model.init_shapes(sample_data)
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    train_loss_out  = []
    train_nloss_out = []
    train_wloss_out = []

    test_loss_out  = []
    test_nloss_out = []
    test_wloss_out = []
    test_mloss_out = []

    start_learn = time.time()
    for epoch in range(num_epochs):
        model.train()
        total_loss  = 0.0
        total_nloss = 0.0
        total_wloss = 0.0
        
        for train_data in train_loader:
            optimizer.zero_grad()
            out = model(train_data.to(device))
            out_per_graph = [out[train_data.ptr[i]:train_data.ptr[i+1]] for i in range(len(train_data.ptr)-1)]
            id_per_graph  = train_data.individual_id
            iron_node_index_per_graph = train_data.iron_node_index

            loss_list  = []
            nloss_list = []
            wloss_list = []
            for i,out_i in enumerate(out_per_graph):
                paht_i       = id_per_graph[i]
                iron_index_i = iron_node_index_per_graph[i] 
                loss_i = PhysicsLossFunction.apply(
                    epoch,
                    paht_i,
                    iron_index_i, 
                    out_i, 
                    directory, 
                    total_element_num
                )
                loss_list.append(loss_i)
                nloss_list.append(PhysicsLossFunction._nloss)
                wloss_list.append(PhysicsLossFunction._wloss)
            
            # print(f"nloss_list {nloss_list}")
            # print(f"wloss_list {wloss_list}")
            # exit(1)
            loss = torch.stack(loss_list).mean()
            loss.backward()

            nloss = sum(nloss_list) / len(nloss_list)
            wloss = sum(wloss_list) / len(wloss_list)
            #loss,_ = tb.mse_loss_pyg(out,scaling_y,train_data.batch)
            optimizer.step()
            total_loss  += loss.item()
            total_nloss += nloss
            total_wloss += wloss
        
        train_loss_out.append(total_loss/len(train_loader))
        train_nloss_out.append(total_nloss/len(train_loader))
        train_wloss_out.append(total_wloss/len(train_loader))
        

        print(f'Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f} NLoss: {total_nloss/len(train_loader)} WLoss: {total_wloss/len(train_loader)}')
        if (epoch + 1) % 10 == 0 or epoch == 0:
            torch.save(model.state_dict(), f"./weight/{varepsilon}/{epoch+1}_network_weights.pth")
            model.eval()  # モデルを評価モードに設定
            OutList    = []
            OutListMSE = []
            OutNList   = []
            OutWList   = []
            IdList     = []
            outlist    = []
            outlistmse = []
            outnlist   = []
            outwlist   = []
            idlist     = [] 
            
            test_loss  = 0.0
            test_nloss = 0.0
            test_wloss = 0.0
            test_mloss = 0.0

            with torch.no_grad():  
                for i,test_data in enumerate(test_loader):
                    is_last = (i == len(test_loader) - 1)
                    out = model(test_data.to(device))  # テストデータの出
                    scaling_y = A_scaling_factor * test_data.y
                    _,eloss = tb.mse_loss_pyg(out,scaling_y,test_data.batch)

                    out_per_graph = [out[test_data.ptr[i]:test_data.ptr[i+1]] for i in range(len(test_data.ptr)-1)]
                    id_per_graph  = test_data.individual_id
                    iron_node_index_per_graph = test_data.iron_node_index
                    loss_list  = []
                    nloss_list = []
                    wloss_list = []
                    for i,out_i in enumerate(out_per_graph):
                        paht_i = id_per_graph[i]
                        iron_index_i = iron_node_index_per_graph[i]
                        loss_i = PhysicsLossFunction.apply(
                            epoch,
                            paht_i,
                            iron_index_i, 
                            out_i, 
                            directory, 
                            total_element_num
                        )

                        loss_list.append(loss_i)
                        nloss_list.append(PhysicsLossFunction._nloss)
                        wloss_list.append(PhysicsLossFunction._wloss)
                    
                    loss  = torch.stack(loss_list).mean()
                    nloss = sum(nloss_list) / len(nloss_list)
                    wloss = sum(wloss_list) / len(wloss_list) 
                    mloss = torch.stack(eloss).mean()

                    idlist.append(test_data.individual_id)
                    outlist.append(loss_list)
                    outnlist.append(nloss_list)
                    outwlist.append(wloss_list)
                    outlistmse.append(eloss)
                    test_loss  += loss.item()  # テスト損失の累積
                    test_nloss += nloss
                    test_wloss += wloss
                    test_mloss += mloss.item()

                    if is_last:
                        OutList.append(outlist)
                        OutNList.append(outnlist)
                        OutWList.append(outwlist)
                        OutListMSE.append(outlistmse)
                        IdList.append(idlist)



            OutList_cpu    = [t.item() for t in tb.flatten_list(OutList)]
            OutNList_cpu   = [t for t in tb.flatten_list(OutNList)]
            OutWList_cpu   = [t for t in tb.flatten_list(OutWList)]
            OutListMSE_cpu = [t.item() for t in tb.flatten_list(OutListMSE)]
            IdList      = tb.flatten_list(IdList)
            tb.write_five_lists_to_csv(IdList,OutList_cpu,OutNList_cpu,OutWList_cpu,OutListMSE_cpu,f"./csv/{varepsilon}/{epoch+1}_table.csv",("id","FE-PINN-loss","N-Loss","W-Loss","MSE"))
            test_loss_out.append(test_loss/len(test_loader))
            test_nloss_out.append(test_nloss/len(test_loader))
            test_wloss_out.append(test_wloss/len(test_loader))
            test_mloss_out.append(test_mloss/len(test_loader))
            print(f'Test Loss after epoch {epoch+1}: {test_loss/len(test_loader):.4f} NLoss: {test_nloss/len(test_loader)} WLoss: {test_wloss/len(test_loader)}')
        
        tb.write_three_lists_to_csv(tb.flatten_list(train_loss_out),tb.flatten_list(train_nloss_out),tb.flatten_list(train_wloss_out),f"./csv/{varepsilon}/train_learning.csv",("total_loss","normal_loss","waighted_loss"))
        tb.write_four_lists_to_csv(tb.flatten_list(test_loss_out),tb.flatten_list(test_nloss_out),tb.flatten_list(test_wloss_out),tb.flatten_list(test_mloss_out),f"./csv/{varepsilon}/test_learning.csv",("total_loss","normal_loss","waighted_loss","MSE"))


    end_learn = time.time()
    print(f"epoch num  :: {num_epochs}")
    print(f"learn time :: {end_learn - start_learn}[s]")


 
    # train_csv_path = f"./csv/{varepsilon}/train_learning_curve.csv"
    # test_csv_path  = f"./csv/{varepsilon}/test_learning_curve.csv"  

    # with open(train_csv_path, mode='w', newline='', encoding='utf-8') as file:
    #     writer = csv.writer(file)
    #     writer.writerow(train_loss_out)

    # with open(test_csv_path, mode='w', newline='', encoding='utf-8') as file:
    #     writer = csv.writer(file)
    #     writer.writerow(test_loss_out)



