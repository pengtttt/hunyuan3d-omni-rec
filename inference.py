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

import sys

# ====== 调试模式（VSCode/F5 运行时启用） ========
if __name__ == "__main__" and sys.argv[0].endswith("inference.py") and len(sys.argv) == 1:
    sys.argv += [
        "--control_type", "point"
    ]
# ==============================================

# Load libgcc_s library to prevent runtime issues
import ctypes
# libgcc_s = ctypes.CDLL('libgcc_s.so.1')

# Set GPU device (can be overridden by command line arguments)
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Ignore all warnings
import warnings
warnings.filterwarnings('ignore')

import io
import json
import random
import argparse
import torch
import trimesh
import glob
import shutil
import numpy as np
from PIL import Image
from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline
from hy3dshape.preprocessors import ImageProcessorV2
from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover
import tkinter as tk
from tkinter import filedialog, messagebox


def save_ply_points(filename: str, points: np.ndarray) -> None:
    """
    Save 3D points to a PLY format file.
    
    This function exports a point cloud to the PLY (Polygon File Format) which
    can be viewed in 3D visualization software like MeshLab or Blender.
    
    Args:
        filename (str): Output PLY file path
        points (np.ndarray): Array of 3D points with shape [N, 3]
        
    Returns:
        None
    """
    with open(filename, 'w') as f:
        # Write PLY header
        f.write('ply\n')
        f.write('format ascii 1.0\n')
        f.write('element vertex %d\n' % len(points))
        f.write('property float x\n')
        f.write('property float y\n')
        f.write('property float z\n')
        f.write('end_header\n')
        
        # Write point coordinates
        for point in points:
            f.write('%f %f %f\n' % (point[0], point[1], point[2]))


def normalize_mesh(mesh: trimesh.Trimesh, scale: float = 0.9999) -> trimesh.Trimesh:
    """
    Normalize a 3D mesh to fit within a centered cube.
    
    This function centers the mesh at the origin and scales it to fit within
    a cube of the specified scale range [-scale, scale]. This normalization
    is essential for consistent model training and inference.
    
    Args:
        mesh (trimesh.Trimesh): Input mesh to normalize
        scale (float): Target scale range. Mesh will fit in [-scale, scale]. Defaults to 0.9999.
        
    Returns:
        trimesh.Trimesh: Normalized mesh centered at origin
    """
    # Calculate bounding box
    bbox = mesh.bounds
    center = (bbox[1] + bbox[0]) / 2  # Center point
    scale_ = (bbox[1] - bbox[0]).max()  # Maximum dimension
    
    # Apply centering and scaling transformations
    mesh.apply_translation(-center)  # Move to origin
    mesh.apply_scale(1 / scale_ * 2 * scale)  # Scale to target range
    return mesh

def postprocess(mesh, file_name, save_dir, sampled_point, image_file):
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh.export(os.path.join(save_dir, '%s.glb' % (file_name)))
    save_ply_points(os.path.join(save_dir, '%s.ply' % file_name), sampled_point.cpu().numpy())
    shutil.copy(image_file, os.path.join(save_dir, '%s.png' % file_name))

def save_outputs(mesh, file_name, save_dir, sampled_point, image_file):
    mesh.export(os.path.join(save_dir, '%s.glb' % (file_name)))
    save_ply_points(os.path.join(save_dir, '%s.ply' % file_name), sampled_point.cpu().numpy())
    shutil.copy(image_file, os.path.join(save_dir, '%s.png' % file_name))

def prompt_point_inputs():
    root = tk.Tk()
    root.withdraw()
    try:
        imgs_dir = filedialog.askdirectory(title="选择图片所在文件夹")
        plys_dir = filedialog.askdirectory(title="选择点云所在文件夹")
    finally:
        root.destroy()
        del root

    if not imgs_dir or not os.path.isdir(imgs_dir):
        print("未选择有效的图片文件夹，已取消。")
        return None
    if not plys_dir or not os.path.isdir(plys_dir):
        print("未选择有效的点云文件夹，已取消。")
        return None

    root = tk.Tk()
    root.withdraw()
    try:
        do_postprocess = messagebox.askyesno("后处理选项", "是否进行后处理（移除漂浮物和退化面）？")
    finally:
        root.destroy()
        del root

    return imgs_dir, plys_dir, do_postprocess

def infer_bbox(pipeline, data_json: str, save_dir: str) -> None:
    """
    Perform 3D generation with bounding box control.
    
    This function generates 3D models conditioned on input images and 3D bounding boxes.
    The bounding box provides spatial constraints for the generated geometry.
    
    Args:
        gpu_id (int): GPU device ID to use for inference
        num_gpu (int): Total number of GPUs (for potential distributed inference)
        data_json (str): Path to JSON file containing image paths and bounding box data
        save_dir (str): Directory to save generated 3D models and outputs
        
    Returns:
        None
        
    Expected JSON format:
        {
            "image": ["path/to/image1.png", "path/to/image2.png", ...],
            "bbox": [[x_min, y_min, z_min, x_max, y_max, z_max], ...]
        }
        
    Outputs:
        - {filename}_{bbox_coords}.glb: Generated 3D mesh in GLB format
        - {filename}_{bbox_coords}.ply: Point cloud representation
        - {filename}_{bbox_coords}.png: Copy of input image
    """
    # Load input data from JSON file
    data = json.load(open(data_json))
    image_files = data['image']
    bboxs = data['bbox']
    
    total_files = len(image_files)
    os.makedirs(save_dir, exist_ok=True)
    print(f"Processing {total_files} images with bounding box control...")

    # Process each image-bbox pair
    for i in range(total_files):
        image_file = image_files[i]
        bbox = bboxs[i]
        print(f"Processing: {image_file}")

        # Validate input file exists
        if not os.path.exists(image_file):
            print(f"Warning: Image file {image_file} does not exist, skipping...")
            continue
            
        # Prepare bounding box tensor [1, 1, 6] format
        bbox = torch.FloatTensor(bbox).unsqueeze(0).unsqueeze(0).to(pipeline.device).to(pipeline.dtype)
        print(f"Bounding box shape: {bbox.shape}")

        # Run inference with bounding box conditioning
        result = pipeline(
            image=image_file,
            bbox=bbox,
            num_inference_steps=50,      # Number of denoising steps
            octree_resolution=512,       # 3D resolution for octree representation
            mc_level=0,                  # Marching cubes iso-level
            guidance_scale=4.5,          # Classifier-free guidance strength
            generator=torch.Generator('cuda').manual_seed(1234),  # Fixed seed for reproducibility
        )
        
        # Extract results
        mesh = result['shapes'][0][0]  # Generated 3D mesh
        sampled_point = result['sampled_point'][0]  # Sampled point cloud
        
        print(f"Generated mesh: {type(mesh)}")
        print(f"Mesh info: {mesh}")

        # Optional post-processing (commented out by default)
        mesh = FloaterRemover()(mesh)      # Remove floating geometry
        mesh = DegenerateFaceRemover()(mesh)  # Remove degenerate faces
        
        # Generate output filename with bbox coordinates
        base_name = image_file.split("/")[-1].split('.')[0]
        bbox_coords = f"{bbox[0][0][0].item()}_{bbox[0][0][1].item()}_{bbox[0][0][2].item()}"
        file_name = f"{base_name}_{bbox_coords}"
        
        # Save outputs
        postprocess(mesh, file_name, save_dir, sampled_point, image_file)


def infer_pose(pipeline, images: list, pose_dict: dict, save_dir: str) -> None:
    """
    Perform 3D generation with skeletal pose control.
    
    This function generates 3D human models conditioned on input images and skeletal pose
    information. The pose control allows for generating characters in specific poses.
    
    Args:
        gpu_id (int): GPU device ID to use for inference
        num_gpu (int): Total number of GPUs (for potential distributed inference)
        images (list): List of input image file paths
        pose_dict (dict): Dictionary mapping pose names to bone point JSON file paths
        save_dir (str): Directory to save generated 3D models and outputs
        
    Returns:
        None
        
    Expected pose_dict format:
        {
            "pose_name1": "path/to/bone_points_v2.json",
            "pose_name2": "path/to/bone_points_v2.json",
            ...
        }
        
    Outputs:
        - {filename}_{pose_name}.glb: Generated 3D mesh in GLB format
        - {filename}_{pose_name}.ply: Point cloud representation
        - {filename}_{pose_name}.png: Copy of input image
    """
    
    os.makedirs(save_dir, exist_ok=True)
    total_files = len(images)
    
    for i in range(total_files):
        image_file = images[i]
        print(image_file)
        if not os.path.exists(image_file):
            print(f"文件路径{image_file}不存在。")
            continue
        for pose_key in pose_dict.keys():
            bone_path = pose_dict[pose_key]

            bone_points = torch.from_numpy(np.loadtxt(bone_path)).to(pipeline.device).to(pipeline.dtype).unsqueeze(0)
            print(f"pose: {bone_points.shape}")

            result = pipeline(
                image=image_file,
                pose=bone_points,
                num_inference_steps=50,
                octree_resolution=512,
                mc_level=0,
                guidance_scale=4.5,
                generator=torch.Generator('cuda').manual_seed(1234),
            )
            mesh = result['shapes'][0][0]
            sampled_point = result['sampled_point'][0] 
            file_name = image_file.split("/")[-1].split('.')[0] + "_" + pose_key
            postprocess(mesh, file_name, save_dir, sampled_point, image_file)


def infer_point(pipeline, imgs_dir: str, plys_dir: str, do_postprocess: bool) -> None:
    """
    Perform 3D generation with point cloud control.
    
    修改后：使用启动时选择的图片和点云文件夹，并使用后处理选项；
    结果保存至与图片文件夹同一级地址下的 result 目录
    
    Args:
        pipeline: 3D生成管道
        imgs_dir: 图片文件夹
        plys_dir: 点云文件夹
        do_postprocess: 是否后处理
        
    Returns:
        None
    """
    guidance_scale = 4.5  # ptj
    
    # 获取所有图片文件（支持常见格式）
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(imgs_dir, ext)))
    # 获取所有PLY点云文件
    ply_files = glob.glob(os.path.join(plys_dir, '*.ply'))
    
    # 检查文件数量
    if not image_files:
        print(f"警告：在{imgs_dir}目录下未找到任何图片文件！")
        return
    if not ply_files:
        print(f"警告：在{plys_dir}目录下未找到任何PLY点云文件！")
        return
    
    print(f"找到 {len(image_files)} 张图片，{len(ply_files)} 个点云文件，总计 {len(image_files)*len(ply_files)} 个组合")
    print(f"当前使用的guidance_scale值：{guidance_scale}")
    
    # 结果保存至与图片文件夹同一级地址下
    parent_dir = os.path.dirname(os.path.abspath(imgs_dir))
    save_dir = os.path.join(parent_dir, "result")
    os.makedirs(save_dir, exist_ok=True)

    # 笛卡尔积遍历所有图片-点云组合
    combo_idx = 0
    for img_path in image_files:
        for ply_path in ply_files:
            combo_idx += 1
            print(f"\n处理组合 {combo_idx}/{len(image_files)*len(ply_files)}:")
            print(f"  图片: {img_path}")
            print(f"  点云: {ply_path}")
            
            # 检查文件是否存在
            if not os.path.exists(img_path):
                print(f"  跳过：图片文件{img_path}不存在")
                continue
            if not os.path.exists(ply_path):
                print(f"  跳过：点云文件{ply_path}不存在")
                continue

            # 加载并归一化点云/网格
            try:
                mesh = trimesh.load(ply_path)
                mesh = normalize_mesh(mesh, scale=0.98)
                surface = mesh.vertices
                surface = torch.FloatTensor(surface).unsqueeze(0)
                surface = surface.to(pipeline.device).to(pipeline.dtype)
            except Exception as e:
                print(f"  错误：加载/处理点云{ply_path}失败 - {str(e)}")
                continue

            # 执行推理
            try:
                result = pipeline(
                    image=img_path,
                    point=surface,
                    num_inference_steps=50,
                    octree_resolution=512,
                    mc_level=0,
                    guidance_scale=guidance_scale,  # 使用统一定义的变量
                    generator=torch.Generator('cuda').manual_seed(1234),
                )
            except Exception as e:
                print(f"  错误：推理失败 - {str(e)}")
                continue
            
            # 提取结果
            mesh = result['shapes'][0][0]
            sampled_point = result['sampled_point'][0]

            # 生成唯一的文件名（图片名_with_点云名_gui=guidance_scale）
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            ply_name = os.path.splitext(os.path.basename(ply_path))[0]
            file_name = f"{img_name}_with_{ply_name}_gui={guidance_scale}"
            
            # 保存结果（根据是否后处理）
            if do_postprocess:
                postprocess(mesh, file_name, save_dir, sampled_point, img_path)
            else:
                save_outputs(mesh, file_name, save_dir, sampled_point, img_path)
            print(f"  完成：输出文件名为 {file_name}")

    print(f"\n所有组合处理完成！总计处理 {combo_idx} 个组合")

def infer_voxel(pipeline, data_json: str, save_dir: str) -> None:
    """
    Perform 3D generation with voxel control.
    
    This function generates 3D models conditioned on input images and voxel representations.
    The voxel input provides volumetric guidance for the generated 3D structure.
    
    Args:
        gpu_id (int): GPU device ID to use for inference
        num_gpu (int): Total number of GPUs for distributed processing
        data_json (str): Path to JSON file containing image paths and voxel data
        save_dir (str): Directory to save generated 3D models and outputs
        
    Returns:
        None
        
    Expected JSON format:
        {
            "image": ["path/to/image1.png", "path/to/image2.png", ...],
            "voxel": ["path/to/voxel1.obj", "path/to/voxel2.ply", ...]
        }
        
    Outputs:
        - {uid}/{filename}.glb: Generated 3D mesh in GLB format (with post-processing)
        - {uid}/{filename}.ply: Point cloud representation
        - {uid}/{filename}.png: Copy of input image
        
    Note:
        This function includes post-processing with FloaterRemover and DegenerateFaceRemover
        for cleaner output meshes.
    """
    # torch.cuda.set_device(gpu_id)
    data = json.load(open(data_json))
    image_files = data['image']
    mesh_files= data['voxel']

    # Split data across multiple GPUs
    total_files = len(image_files)  # Total number of files to process

    os.makedirs(save_dir, exist_ok=True)

    for i in range(total_files):
        data_uid = image_files[i].split("/")[-2]
        save_dir_uid = os.path.join(save_dir, data_uid)
        os.makedirs(save_dir_uid, exist_ok=True)
        mesh_file = mesh_files[i]
        image_file = image_files[i]
        print(image_file)
        
        if not os.path.exists(mesh_file):
            print(f"文件路径{mesh_file}不存在。")
            continue
        if not os.path.exists(image_file):
            print(f"文件路径{image_file}不存在。")
            continue

        mesh = trimesh.load(mesh_file)
        rotation_matrix = trimesh.transformations.rotation_matrix(
            angle=np.radians(-90),
            direction=[1, 0, 0])
        mesh.apply_transform(rotation_matrix)
        mesh = normalize_mesh(mesh)
        surface = mesh.sample(81920)
        surface = torch.FloatTensor(surface).unsqueeze(0)
        surface = surface.to(pipeline.device).to(pipeline.dtype)

        result = pipeline(
            image=image_file,
            voxel=surface,
            num_inference_steps=50,
            octree_resolution=512,
            mc_level=0,
            guidance_scale=4.5,
            generator=torch.Generator('cuda').manual_seed(1234),
        )
        mesh = result['shapes'][0][0]#[0]
        # image = result['images'][0]
        sampled_point = result['sampled_point'][0]#[0]
        file_name = image_file.split("/")[-1].split('.')[0]
        # post-process
        postprocess(mesh, file_name, save_dir, sampled_point, image_file)


def get_args():
    parser = argparse.ArgumentParser(
        description='Hunyuan3D-Omni Multi-Modal Inference Script',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--num_gpu', type=int, default=1)
    parser.add_argument('--save_dir', type=str, default="./omni_inference_results", help='Output directory')
    parser.add_argument('--control_type', type=str, required=True, choices=["voxel", "point", 'pose', 'bbox'], default="point")

    parser.add_argument('--repo_id', type=str, default="tencent/Hunyuan3D-Omni", help='ModelID on HuggingFace')
    parser.add_argument('--use_ema', action='store_true', help='Use EMA model for inference')
    parser.add_argument('--flashvdm', action='store_true', help='Use FlashVDM for faster decoding')
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    # Configure command line arguments
    args = get_args()
    point_inputs = None
    if args.control_type == "point":
        point_inputs = prompt_point_inputs()
        if point_inputs is None:
            sys.exit(0)

    # Demonstration of various-condition 3D generation capabilities
    print("=" * 80)
    print("HUNYUAN3D-OMNI VARIOUS-CONDITION INFERENCE DEMO")
    print("=" * 80)

    # initial
    args.repo_id = os.getcwd() # ptj
    print(f"From Pretrained: {args.repo_id}")
    pipeline = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(
        args.repo_id,
        fast_decode=args.flashvdm
    )

    # 1. Bounding Box Control Inference
    if args.control_type == "bbox":
        print("\n" + "=" * 80)
        print("1. Running Bounding Box Control Inference...")
        bbox_data_path = "./demos/bbox/data.json"
        bbox_output_dir = os.path.join(args.save_dir, "3domni_bbox")
        infer_bbox(pipeline, bbox_data_path, bbox_output_dir)
        print("Finished Bounding Box Control Inference")

    # 2. Pose Control Inference
    if args.control_type == "pose":
        print("\n" + "=" * 80)
        print("2. Running Pose Control Inference...")
        pose_configs = {
            "a_pose": "./demos/pose/a_pose_bone.txt",
            "handup_pose": "./demos/pose/handup_pose_bone.txt",
            "sky_pose": "./demos/pose/sky_pose_bone.txt",
        }
        pose_images = glob.glob("./demos/pose/*.png")
        pose_output_dir = os.path.join(args.save_dir, "3domni_pose")
        infer_pose(pipeline, pose_images, pose_configs, pose_output_dir)
        print("Finished Pose Control Inference")

    # 3. Point Cloud Control Inference (修改后的逻辑)
    if args.control_type == "point":
        print("\n" + "=" * 80)
        print("3. Running Point Cloud Control Inference...")
        infer_point(pipeline, *point_inputs)
        print("Finished Point Cloud Control Inference")

    # 4. Voxel Control Inference
    if args.control_type == "voxel":
        print("\n" + "=" * 80)
        print("4. Running Voxel Control Inference...")
        voxel_data_path = "./demos/voxel/data.json"
        voxel_output_dir = os.path.join(args.save_dir, "3domni_voxel")
        infer_voxel(pipeline, voxel_data_path, voxel_output_dir)
        print("Finished Voxel Control Inference")
    
    print("\n" + "=" * 80)
    print("INFERENCE COMPLETED SUCCESSFULLY")
    print("=" * 80)
