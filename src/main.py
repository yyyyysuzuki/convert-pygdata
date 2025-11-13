import numpy as np
import toolbox as tb
import graph as gh
import data_loader as dl
import os
np.set_printoptions(precision=10, suppress=False)

PTH_MESH     = "../data/template_mesh.json"
PTH_GRAPH    = "../data/template_graph.json"
PTH_INDEX    = "../data/element_index.csv"
PTH_DATA     = "../data/material/"
MAXNUM       = 2

total_element_num = 2020
total_node_num    = 1070

# objects_graph = gh.graph(PTH_DATA, PTH_MESH, PTH_GRAPH, PTH_INDEX, MAXNUM)
# data_exp      = objects_graph[0]
# ironlist_exp  = data_exp.iron_node_index
# tb.write_list_to_csv(ironlist_exp, "../result/ironlist_newfunc.csv")

# view_all(data_exp)
# # print(f"{v:.10f}" for v in data_exp.x[:,1])

def view_all(object_graph):
    for i in range(object_graph.x.size(1)):
        tb.plot_pyg_graph(
            object_graph,
            object_graph.pos.cpu().numpy(),
            object_graph.x[:,i].cpu().numpy(), 
            object_graph.x[:,i].min().item(),
            object_graph.x[:,i].max().item(),
            f"../result/graph{i}_newfunc.png")
        
def main():
    objects_graph = gh.graph(PTH_DATA, PTH_MESH, PTH_GRAPH, PTH_INDEX, MAXNUM)
    # data_list,_ = dl.json_to_data(
    #     MAXNUM,
    #     PTH_INDEX,
    #     PTH_DATA,
    #     PTH_GRAPH,
    #     total_element_num,
    #     total_node_num)
    
    data_exp      = objects_graph[0]
    print(data_exp.individual_id)
    ironlist_exp  = data_exp.iron_node_index
    os.makedirs("../result", exist_ok=True)
    tb.write_list_to_csv(ironlist_exp, "../result/ironlist_newfunc.csv")

    view_all(data_exp)

if __name__ == "__main__":
    main()