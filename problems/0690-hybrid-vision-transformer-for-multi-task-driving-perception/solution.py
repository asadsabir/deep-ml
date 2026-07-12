import numpy as np

def hybrid_vit_multitask(image, patch_conv_w, patch_conv_b, pos_emb,attn_Wq, attn_Wk, attn_Wv, attn_Wo,num_heads,task_heads):
    """
    Hybrid Vision Transformer for multi-task driving perception.

    Args:
        image: numpy array (H, W, C)
        patch_conv_w: numpy array (D, kH, kW, C)
        patch_conv_b: numpy array (D,)
        pos_emb: numpy array (N, D)
        attn_Wq: numpy array (D, D)
        attn_Wk: numpy array (D, D)
        attn_Wv: numpy array (D, D)
        attn_Wo: numpy array (D, D)
        num_heads: int
        task_heads: dict {name: (W, b)}

    Returns:
        dict {name: numpy array (N, out_dim)}
    """

    embed_d, kH, kW, C = patch_conv_w.shape
    H, W, C = image.shape
    patches = image
        
    if H != kH:
        patches = np.stack(np.split(patches,int(H/kH)))
        if W != kW:
            patches = np.concatenate(np.split(patches,int(W/kW),-2),0)
            
    elif W != kW:
        patches = np.stack(np.split(patches,int(W/kW),-2))
    else:
        patches = np.array([patches])
    
    # patches size (N, kH, kW, C)
    num_patches = patches.shape[0]
    num_cells = kH * kW * C
    #print('patches',patches.shape)
    patches = np.reshape(patches,(num_patches, num_cells))
    pcw_flat = np.reshape(patch_conv_w, (embed_d, num_cells))
    embeddings = (patches @ np.transpose(pcw_flat) ) + patch_conv_b
    embeddings += pos_emb
    #print('embeddings',embeddings)
    
    def project_and_split(embeddings,attn_w):
        proj = embeddings @ attn_w
        proj = np.stack(np.split(proj,num_heads,1))
        return proj
        
    Q = project_and_split(embeddings,attn_Wq)
    K = project_and_split(embeddings,attn_Wk)
    V = project_and_split(embeddings,attn_Wv)
    # print('Q',Q.shape)
    # print('K',K.shape)
    # print('V',V.shape)
    
    def softmax(A):
        mask = np.ones_like(A)
        # mask = (mask - 1) * -1
        
        row_max_A = np.max(A,1)
        row_max_A = np.expand_dims(row_max_A,row_max_A.ndim)
        row_max_A = np.repeat(row_max_A,A.shape[1],2)
        #print("row_max",row_max_A.shape)
        
        stable = A - row_max_A
        exp_A = np.exp(stable)
        sum_exp_A = exp_A @ mask
        sum_exp_A = np.diagonal(sum_exp_A,0,1,2).copy() #(num_heads, num_patches)
        sum_exp_A = np.expand_dims(sum_exp_A,sum_exp_A.ndim)
        sum_exp_A = np.repeat(sum_exp_A,A.shape[1],2)
        #print('sum_exp_A',sum_exp_A.shape)
        return exp_A / sum_exp_A
        
    
    A = Q @ np.swapaxes(K, -1, -2) #np.matrix_transpose(K) #matmul 
    A = A / (K.shape[1] ** 0.5) #scale
    A = softmax(A)
    A = A @ V
    #print('A',A)
    output = np.concatenate(A,-1)
    output = output @ attn_Wo + embeddings
    #print('output',output.shape)
    pred = {}
    for task, mlp in task_heads.items():
        W,b = mlp
        # print("W",W)
        # print("b",b)
        # print("output",output)
        pred[task] = output @ W + b
    return pred