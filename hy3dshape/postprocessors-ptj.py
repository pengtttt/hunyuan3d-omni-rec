# -*- coding: utf-8 -*-
"""
Tencent is pleased to support the open source community by making Tencent Hunyuan 3D Omni available.

Copyright (C) 2025 Tencent.  All rights reserved. The below software and/or models in this 
distribution may have been modified by Tencent ("Tencent Modifications"). All Tencent Modifications 
are Copyright (C) Tencent.

Tencent Hunyuan 3D Omni is licensed under the TENCENT HUNYUAN 3D OMNI COMMUNITY LICENSE AGREEMENT 
except for the third-party components listed below, which is licensed under different terms. 
Tencent Hunyuan 3D Omni does not impose any additional limitations beyond what is outlined in the 
respective licenses of these third-party components. Users must comply with all terms and conditions 
of original licenses of these third-party components and must ensure that the usage of the third party 
components adheres to all relevant laws and regulations. 

For avoidance of doubts, Tencent Hunyuan 3D Omni means training code, inference-enabling code, parameters, 
and/or weights of this Model, which are made publicly available by Tencent in accordance with TENCENT 
HUNYUAN 3D OMNI COMMUNITY LICENSE AGREEMENT.
"""

import os
import tempfile
import time
import uuid
from typing import Union

import numpy as np
import pymeshlab
import requests
import torch
import trimesh

# ===================== 新增：通用临时文件工具函数（核心修改） =====================
def get_project_temp_dir():
    """获取项目内的临时目录，统一管理所有临时文件"""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    temp_dir = os.path.join(project_root, "hy3d_temp")  # 项目内专属临时目录
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir

def create_project_temp_file(suffix='.ply'):
    """在项目临时目录创建唯一临时文件，返回文件路径"""
    temp_dir = get_project_temp_dir()
    # 用uuid生成唯一文件名，避免冲突
    temp_filename = f"temp_mesh_{uuid.uuid4().hex}{suffix}"
    temp_path = os.path.join(temp_dir, temp_filename)
    return temp_path
# ================================================================================

class Latent2MeshOutput(object):
    def __init__(self):
        self.mesh_v = None
        self.mesh_f = None


def load_mesh(path):
    if path.endswith(".glb"):
        mesh = trimesh.load(path, process=False)
    else:
        mesh = pymeshlab.MeshSet()
        mesh.load_new_mesh(path)
    return mesh


def reduce_face(mesh: pymeshlab.MeshSet, max_facenum: int = 200000):
    mesh.apply_filter(
        "meshing_decimation_quadric_edge_collapse",
        targetfacenum=max_facenum,
        qualitythr=1.0,
        preserveboundary=True,
        boundaryweight=3,
        preservenormal=True,
        preservetopology=True,
        autoclean=True
    )
    return mesh


def remove_floater(mesh: pymeshlab.MeshSet):
    # 第一步：如果输入是Trimesh，先转换为MeshSet（解决类型问题）
    if isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh2pymeshlab(mesh)  # 调用修复后的转换函数

    # 第二步：校验类型，避免转换失败（兜底）
    if not isinstance(mesh, pymeshlab.MeshSet):
        raise ValueError(f"mesh必须是pymeshlab.MeshSet，当前类型：{type(mesh)}")

    # 第三步：执行浮点数移除（适配旧版本pymeshlab参数）
    try:
        # 优先尝试旧参数名（适配Linux/旧版本）
        mesh.apply_filter("compute_selection_by_small_disconnected_components_per_face",
                        nbfaceratio=0.005)
    except pymeshlab.PyMeshLabException:
        # 兼容新版本参数名
        mesh.apply_filter("compute_selection_by_small_disconnected_components_per_face",
                        min_component_size=500)
    
    mesh.apply_filter("delete_selected_faces")
    mesh.apply_filter("remove_unreferenced_vertices")
    return mesh


def pymeshlab2trimesh(mesh: pymeshlab.MeshSet):
    """
    修复：将pymeshlab.MeshSet转换为trimesh.Trimesh（写入项目目录，避开系统Temp）
    """
    # 1. 创建项目内临时文件（替代系统Temp）
    temp_path = create_project_temp_file(suffix='.ply')
    
    try:
        # 2. 保存网格到项目临时目录
        mesh.save_current_mesh(temp_path)
        # 3. 加载为trimesh.Trimesh
        tri_mesh = trimesh.load(temp_path, file_type="ply")
        
        # 处理Scene类型（兼容多网格场景）
        if isinstance(tri_mesh, trimesh.Scene):
            combined_mesh = trimesh.Trimesh()
            for geom in tri_mesh.geometry.values():
                combined_mesh = trimesh.util.concatenate([combined_mesh, geom])
            tri_mesh = combined_mesh
            
        return tri_mesh
    except Exception as e:
        print(f"pymeshlab2trimesh失败：{e}")
        raise
    finally:
        # 4. 清理临时文件（无论成功失败都清理）
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def trimesh2pymeshlab(mesh: trimesh.Trimesh):
    """
    修复：将Trimesh转换为pymeshlab.MeshSet（写入项目目录，解决权限问题）
    """
    # 1. 处理Scene类型（合并多网格）
    if isinstance(mesh, trimesh.scene.Scene):
        temp_mesh = trimesh.Trimesh()
        for idx, obj in enumerate(mesh.geometry.values()):
            if idx == 0:
                temp_mesh = obj
            else:
                temp_mesh = temp_mesh + obj
        mesh = temp_mesh

    # 2. 创建项目内临时文件
    temp_path = create_project_temp_file(suffix='.ply')
    
    try:
        # 3. 导出Trimesh到项目临时文件
        mesh.export(temp_path, file_type="ply")
        # 4. 加载为pymeshlab.MeshSet
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(temp_path)
        return ms
    except Exception as e:
        print(f"trimesh2pymeshlab失败：{e}")
        raise
    finally:
        # 5. 清理临时文件
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def export_mesh(
    input: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput],
    output: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput],
) -> Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput]:
    """ convert output mesh to the type of the input mesh"""
    if type(input) == type(output):
        return output

    if isinstance(input, Latent2MeshOutput):
        mesh = Latent2MeshOutput()
        if isinstance(output, trimesh.Trimesh):
            mesh.mesh_v = output.vertices
            mesh.mesh_f = output.faces
        elif isinstance(output, pymeshlab.MeshSet):
            mesh.mesh_v = output.current_mesh().vertex_matrix()
            mesh.mesh_f = output.current_mesh().face_matrix()
        else:
            mesh = output
    elif isinstance(input, pymeshlab.MeshSet):
        if isinstance(output, Latent2MeshOutput):
            output = trimesh.Trimesh(vertices=output.mesh_v, faces=output.mesh_f)
        if isinstance(output, trimesh.Trimesh):
            mesh = trimesh2pymeshlab(output)
        else:
            mesh = output
    elif isinstance(input, (trimesh.Trimesh, str)):
        if isinstance(output, Latent2MeshOutput):
            output = trimesh.Trimesh(vertices=output.mesh_v, faces=output.mesh_f)
        if isinstance(output, pymeshlab.MeshSet):
            mesh = pymeshlab2trimesh(output)
        else:
            mesh = output
    else:
        raise Exception("input type not supported")
    return mesh


def import_pymeshlab_mesh(mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str]) -> pymeshlab.MeshSet:
    if isinstance(mesh, str):
        mesh = load_mesh(mesh)
    elif isinstance(mesh, Latent2MeshOutput):
        mesh = pymeshlab.MeshSet()
        mesh_pymeshlab = pymeshlab.Mesh(vertex_matrix=mesh.mesh_v, face_matrix=mesh.mesh_f)
        mesh.add_mesh(mesh_pymeshlab, "converted_mesh")

    if isinstance(mesh, (trimesh.Trimesh, trimesh.scene.Scene)):
        mesh = trimesh2pymeshlab(mesh)

    return mesh


def import_trimesh_mesh(mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str]) -> trimesh.Trimesh:
    if isinstance(mesh, str):
        mesh = load_mesh(mesh)
    elif isinstance(mesh, Latent2MeshOutput):
        mesh = trimesh.Trimesh(mesh.mesh_v, mesh.mesh_f)
    if isinstance(mesh, pymeshlab.MeshSet):
        mesh = pymeshlab2trimesh(mesh)
    return mesh


class FaceReducer:
    def __call__(
        self,
        mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str],
        max_facenum: int = 10000
    ) -> Union[pymeshlab.MeshSet, trimesh.Trimesh]:
        ms = import_pymeshlab_mesh(mesh)
        ms = reduce_face(ms, max_facenum=max_facenum)
        mesh = export_mesh(mesh, ms)
        return mesh


def mesh_normalize(mesh):
    """
    Normalize mesh vertices to sphere
    """
    scale_factor = 1.2
    vtx_pos = np.asarray(mesh.vertices)
    max_bb = (vtx_pos - 0).max(0)[0]
    min_bb = (vtx_pos - 0).min(0)[0]

    center = (max_bb + min_bb) / 2

    scale = torch.norm(torch.tensor(vtx_pos - center, dtype=torch.float32), dim=1).max() * 2.0

    vtx_pos = (vtx_pos - center) * (scale_factor / float(scale))
    mesh.vertices = vtx_pos

    return mesh


class FloaterRemover:
    def __call__(
        self,
        mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str],
    ) -> Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput]:
        ms = import_pymeshlab_mesh(mesh)
        ms = remove_floater(ms)
        mesh = export_mesh(mesh, ms)
        return mesh


class DegenerateFaceRemover:
    def __call__(
        self,
        mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str],
    ) -> Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput]:
        """
        修复：DegenerateFaceRemover使用项目临时目录，避开系统Temp权限问题
        """
        ms = import_pymeshlab_mesh(mesh)

        # ===================== 核心修改：替换系统Temp为项目临时目录 =====================
        # 原代码：with tempfile.NamedTemporaryFile(suffix='.ply', delete=True) as temp_file:
        # 新逻辑：使用项目内临时文件
        temp_path = create_project_temp_file(suffix='.ply')
        try:
            ms.save_current_mesh(temp_path)
            ms = pymeshlab.MeshSet()
            ms.load_new_mesh(temp_path)
        except Exception as e:
            print(f"DegenerateFaceRemover失败：{e}")
            raise
        finally:
            # 清理临时文件
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
        # ================================================================================

        mesh = export_mesh(mesh, ms)
        return mesh