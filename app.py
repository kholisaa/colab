import os
import tempfile
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st

# ==========================================
# 1. ARSITEKTUR DGCNN
# ==========================================
def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx

def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)
    _, num_dims, _ = x.size()
    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature

class DGCNN_MultiLabel(nn.Module):
    def __init__(self, num_classes, k=20):
        super(DGCNN_MultiLabel, self).__init__()
        self.k = k
        self.bn1, self.bn2, self.bn3, self.bn4 = nn.BatchNorm2d(64), nn.BatchNorm2d(64), nn.BatchNorm2d(128), nn.BatchNorm2d(256)
        self.bn5, self.bn6, self.bn7 = nn.BatchNorm1d(1024), nn.BatchNorm1d(512), nn.BatchNorm1d(256)
        
        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, kernel_size=1, bias=False), self.bn1, nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(128, 64, kernel_size=1, bias=False), self.bn2, nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(128, 128, kernel_size=1, bias=False), self.bn3, nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(256, 256, kernel_size=1, bias=False), self.bn4, nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, 1024, kernel_size=1, bias=False), self.bn5, nn.LeakyReLU(negative_slope=0.2))
        
        self.linear1 = nn.Linear(2048, 512, bias=False)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(512, 256)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(256, num_classes)

    def forward(self, x):
        batch_size = x.size(0)
        x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]
        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]
        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]
        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]
        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.conv5(x)
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        x = torch.cat((x1, x2), 1)
        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        x = self.linear3(x)
        return x

# ==========================================
# 2. ARSITEKTUR POINTNET++
# ==========================================
def square_distance(src, dst):
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def index_points(points, idx):
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]

def farthest_point_sample(xyz, npoint):
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids

def query_ball_point(radius, nsample, xyz, new_xyz):
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx

class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        xyz = xyz.permute(0, 2, 1)
        if points is not None: points = points.permute(0, 2, 1)
        if self.group_all: new_xyz, new_points = self.sample_and_group_all(xyz, points)
        else: new_xyz, new_points = self.sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)
        new_points = new_points.permute(0, 3, 2, 1) 
        for i, conv in enumerate(self.mlp_convs):
            new_points =  F.relu(self.mlp_bns[i](conv(new_points)))
        new_points = torch.max(new_points, 2)[0]
        return new_xyz.permute(0, 2, 1), new_points

    def sample_and_group(self, npoint, radius, nsample, xyz, points):
        B, N, C = xyz.shape
        fps_idx = farthest_point_sample(xyz, npoint)
        new_xyz = index_points(xyz, fps_idx)
        idx = query_ball_point(radius, nsample, xyz, new_xyz)
        grouped_xyz_norm = index_points(xyz, idx) - new_xyz.view(B, npoint, 1, 3)
        if points is not None:
            new_points = torch.cat([grouped_xyz_norm, index_points(points, idx)], dim=-1)
        else:
            new_points = grouped_xyz_norm
        return new_xyz, new_points

    def sample_and_group_all(self, xyz, points):
        B, N, C = xyz.shape
        new_xyz = torch.zeros(B, 1, C).to(xyz.device)
        grouped_xyz = xyz.view(B, 1, N, C)
        if points is not None: new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
        else: new_points = grouped_xyz
        return new_xyz, new_points

class PointNet2_MultiLabel(nn.Module):
    def __init__(self, num_classes):
        super(PointNet2_MultiLabel, self).__init__()
        self.sa1 = PointNetSetAbstraction(512, 0.2, 32, 3, [64, 64, 128], False)
        self.sa2 = PointNetSetAbstraction(128, 0.4, 64, 128+3, [128, 128, 256], False)
        self.sa3 = PointNetSetAbstraction(None, None, None, 256+3, [256, 512, 1024], True)
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, xyz):
        B = xyz.shape[0]
        l1_xyz, l1_points = self.sa1(xyz, None)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        _, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        x = F.dropout(F.relu(self.bn1(self.fc1(x))), p=0.4, training=self.training)
        x = F.dropout(F.relu(self.bn2(self.fc2(x))), p=0.4, training=self.training)
        return self.fc3(x)

# ==========================================
# 3. FUNGSI LOAD DUA MODEL SEKALIGUS
# ==========================================
@st.cache_resource
def load_both_models():
    # Load DGCNN
    path_dgcnn = "best_model_multilabell.pth"
    if os.path.exists(path_dgcnn):
        ckp_dgcnn = torch.load(path_dgcnn, map_location='cpu')
        classes = ckp_dgcnn.get('classes', ['blankspot', 'dinding tambahan', 'dinding terpotong', 'kanopi', 'valid'])
        model_dgcnn = DGCNN_MultiLabel(len(classes))
        model_dgcnn.load_state_dict(ckp_dgcnn['model_state'])
        model_dgcnn.eval()
    else:
        model_dgcnn = None

    # Load PointNet++
    path_pnet = "best_model_pointnet2.pth"
    if os.path.exists(path_pnet):
        ckp_pnet = torch.load(path_pnet, map_location='cpu')
        classes = ckp_pnet.get('classes', ['blankspot', 'dinding tambahan', 'dinding terpotong', 'kanopi', 'valid'])
        model_pnet = PointNet2_MultiLabel(len(classes))
        model_pnet.load_state_dict(ckp_pnet['model_state'])
        model_pnet.eval()
    else:
        model_pnet = None
        
    return model_dgcnn, model_pnet, classes

# ==========================================
# 4. PREPROCESSING & ENSEMBLE PREDICTIONS
# ==========================================
def process_and_predict(file_path, model_dgcnn, model_pnet, classes):
    pcd = o3d.io.read_point_cloud(file_path)
    points = np.asarray(pcd.points)
    
    if len(points) == 0: raise ValueError("File PCD kosong.")

    # MAGIC FIX: PREPROCESSING FPS YANG BENAR (Mencegah Underfitting di Testing)
    if len(points) > 2048:
        pts_tensor = torch.tensor(points, dtype=torch.float32).unsqueeze(0)
        fps_idx = farthest_point_sample(pts_tensor, 2048)[0]
        points = points[fps_idx.numpy()]
    elif len(points) < 2048:
        idx = np.random.choice(len(points), 2048, replace=True)
        points = points[idx]

    # Normalisasi XYZ
    points = points - np.mean(points, axis=0)
    m = np.max(np.sqrt(np.sum(points**2, axis=1)))
    if m > 0: points = points / m

    # Siapkan Tensor
    inputs = torch.tensor(points, dtype=torch.float32).transpose(0, 1).unsqueeze(0)

    hasil_dgcnn = np.zeros(len(classes))
    hasil_pnet = np.zeros(len(classes))

    with torch.no_grad():
        if model_dgcnn:
            hasil_dgcnn = torch.sigmoid(model_dgcnn(inputs)).squeeze().numpy()
        if model_pnet:
            hasil_pnet = torch.sigmoid(model_pnet(inputs)).squeeze().numpy()

    # MENGGABUNGKAN KEKUATAN (Rata-rata / Ensemble)
    hasil_akhir = (hasil_dgcnn + hasil_pnet) / 2.0
    
    return {c: float(p) * 100 for c, p in zip(classes, hasil_akhir)}, {c: float(p)*100 for c, p in zip(classes, hasil_dgcnn)}, {c: float(p)*100 for c, p in zip(classes, hasil_pnet)}

# ==========================================
# 5. ANTARMUKA WEB
# ==========================================
st.set_page_config(layout="wide")
st.title("🤖 Deteksi Cacat Wadah 3D (Dual AI Ensemble)")
st.write("Menggabungkan kekuatan **DGCNN** (Spesialis Dinding) & **PointNet++** (Spesialis Blankspot)")

model_dgcnn, model_pnet, classes = load_both_models()

if not model_dgcnn or not model_pnet:
    st.error("🚨 File model tidak lengkap! Pastikan `best_model_multilabell.pth` dan `best_model_pointnet2.pth` ada di folder ini.")
else:
    uploaded_file = st.file_uploader("Upload File .PCD", type=['pcd'])
    
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pcd") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
            
        try:
            hasil, det_dgcnn, det_pnet = process_and_predict(tmp_path, model_dgcnn, model_pnet, classes)
            
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.write("📊 **Opini DGCNN:**")
                for n, s in det_dgcnn.items(): st.write(f"- {n}: {s:.1f}%")
            with col2:
                st.write("📊 **Opini PointNet++:**")
                for n, s in det_pnet.items(): st.write(f"- {n}: {s:.1f}%")
            with col3:
                st.write("🧠 **KEPUTUSAN GABUNGAN:**")
                hasil_urut = sorted(hasil.items(), key=lambda x: x[1], reverse=True)
                for nama, skor in hasil_urut:
                    st.write(f"**{nama.upper()}**: {skor:.1f}%")
                    st.progress(int(skor))

            st.markdown("---")
            top_1_nama = hasil_urut[0][0]
            if "valid" in top_1_nama.lower():
                st.success("✅ KESIMPULAN FINAL: Wadah ini **NORMAL / VALID** dan siap digunakan!")
            else:
                st.error("⚠️ KESIMPULAN FINAL: Wadah ini **CACAT / INVALID**!")

        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            if os.path.exists(tmp_path): os.remove(tmp_path)
