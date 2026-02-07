import trimesh
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
import os
from scipy.spatial import KDTree
import gc  # 新增：导入垃圾回收模块，用于释放残留资源
import glob

def estimate_diameter_fps(vertices, iterations=300):
    """
    基于最远点采样（FPS）估计点集直径
    :param vertices: (N, 3) 点集顶点数据
    :param iterations: FPS最大迭代次数（防止不收敛）
    :return: 点集近似直径
    """
    if len(vertices) < 2:
        return 0.0
    
    # 转换为高精度浮点数，避免计算过程中精度丢失
    pts = vertices.astype(np.float64)
    # 随机选取一个初始点作为FPS迭代的起点
    idx = np.random.randint(len(pts))
    p = pts[idx]
    
    max_dist = 0.0          # 记录全局最大距离（点集直径）
    prev_max_dist = 0.0     # 记录上一轮迭代的全局最大距离，用于判断收敛
    cnt = 0                 # 当前迭代计数器，控制最大迭代次数

    # 自适应收敛停止 + 最大迭代次数限制（双重保障）
    while cnt < iterations:
        # 计算当前点p到所有点的欧氏距离（按轴1计算，得到每个点与p的距离）
        dists = np.linalg.norm(pts - p, axis=1)
        # 找到最远点的索引，并提取对应的最远距离
        idx = np.argmax(dists)
        current_max_dist = dists[idx]
        q = pts[idx]  # 提取最远点q，作为下一轮迭代的起点

        # 更新全局最大直径：如果当前最远距离大于历史最大值，则更新
        if current_max_dist > max_dist:
            max_dist = current_max_dist
        
        # 收敛停止条件：至少迭代1次，且距离变化量小于1e-8（无精度提升，提前终止）
        dist_change = abs(max_dist - prev_max_dist)
        if cnt >= 1 and dist_change < 1e-8:
            break
        
        # 更新迭代状态，为下一轮循环做准备
        prev_max_dist = max_dist  # 保存当前最大距离，用于下一轮变化量计算
        p = q                     # 将最远点q作为下一轮迭代的起始点p
        cnt += 1                  # 迭代计数器自增，不超过最大迭代次数上限

    # 打印迭代结果，便于调试收敛情况
    print(f"迭代次数: {cnt}, 直径变化量: {dist_change: .8f}")
    return max_dist

def merge_scene_meshes(scene):
    """
    合并Scene对象中的所有有效Trimesh子网格，返回单个完整网格（解决多部件模型问题）
    :param scene: trimesh.Scene 对象
    :return: 合并后的 trimesh.Trimesh 对象
    """
    if not isinstance(scene, trimesh.Scene):
        raise ValueError("输入对象必须是trimesh.Scene类型")
    
    valid_meshes = []
    # 遍历Scene中所有几何对象，筛选有效Trimesh网格
    for geo in scene.geometry.values():
        if isinstance(geo, trimesh.Trimesh):
            # 过滤无有效顶点/面的空网格
            if len(geo.vertices) > 0 and len(geo.faces) > 0:
                valid_meshes.append(geo)
            else:
                print("警告：跳过空网格（无有效顶点或面数据）")
    
    # 验证有效网格数量
    if len(valid_meshes) == 0:
        raise ValueError("Scene中无有效Trimesh网格可合并")
    elif len(valid_meshes) == 1:
        # 仅单个有效网格，直接返回，无需合并
        return valid_meshes[0]
    else:
        # 合并多个有效网格为单个完整网格
        merged_mesh = trimesh.util.concatenate(valid_meshes)
        print(f"成功合并 {len(valid_meshes)} 个子网格为单个完整网格")
        return merged_mesh

def select_target_file(title):
    """选择目标参考文件（仅文件）"""
    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口
    file_path = ""
    try:
        # 弹出文件选择框，获取路径
        file_path = filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("3D模型/点云文件", "*.stl *.glb *.ply"),
                ("STL网格文件", "*.stl"),
                ("GLB网格文件", "*.glb"),
                ("PLY文件", "*.ply"),
                ("所有文件", "*.*")
            ]
        )
    finally:
        root.destroy()
        del root
    return file_path

def choose_source_type():
    """弹出选择框，让用户选择处理单个文件还是文件夹"""
    choice = {"type": None}  # 用字典存储选择结果（可变对象）
    
    def select_file():
        choice["type"] = "file"
        root.destroy()
    
    def select_folder():
        choice["type"] = "folder"
        root.destroy()
    
    # 创建选择窗口
    root = tk.Tk()
    root.title("选择处理类型")
    root.geometry("300x120")  # 设置窗口大小
    root.resizable(False, False)  # 禁止调整大小
    
    # 居中显示窗口（可选，提升体验）
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = (screen_width - 300) // 2
    y = (screen_height - 120) // 2
    root.geometry(f"300x120+{x}+{y}")
    
    # 添加提示文字
    label = tk.Label(root, text="请选择源数据类型：", font=("Arial", 12))
    label.pack(pady=10)
    
    # 添加按钮
    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=5)
    
    file_btn = tk.Button(btn_frame, text="选择单个文件", width=12, command=select_file, font=("Arial", 10))
    file_btn.grid(row=0, column=0, padx=10)
    
    folder_btn = tk.Button(btn_frame, text="选择文件夹", width=12, command=select_folder, font=("Arial", 10))
    folder_btn.grid(row=0, column=1, padx=10)
    
    # 等待窗口关闭
    root.mainloop()
    del root  # 销毁窗口对象
    return choice["type"]

def select_source_path(title):
    """根据用户选择的类型，选择单个文件或文件夹"""
    # 先让用户选择处理类型
    source_type = choose_source_type()
    if not source_type:
        return ""
    
    root = tk.Tk()
    root.withdraw()
    path = ""
    try:
        if source_type == "file":
            # 选择单个文件
            path = filedialog.askopenfilename(
                title=title + "（单个文件）",
                filetypes=[
                    ("3D模型/点云文件", "*.stl *.glb *.ply"),
                    ("所有文件", "*.*")
                ]
            )
        elif source_type == "folder":
            # 选择文件夹
            path = filedialog.askdirectory(title=title + "（文件夹）")
    finally:
        root.destroy()
        del root
    return path

def load_3d_model(file_path):
    """加载3D文件，合并多部件网格，解决包围盒/缩放仅识别单个solid的问题"""
    file_ext = os.path.splitext(file_path)[1].lower()
    supported_ext = [".stl", ".glb", ".ply"]
    if file_ext not in supported_ext:
        raise ValueError(f"不支持的文件格式：{file_ext}")
    
    obj = trimesh.load(file_path)
    obj_type = None
    mesh = None
    point_cloud = None
    
    # 处理GLB格式（Scene对象，合并所有有效子网格）
    if file_ext == ".glb" and isinstance(obj, trimesh.Scene):
        mesh = merge_scene_meshes(obj)
        obj_type = "mesh"
    # 处理STL格式（兼容Trimesh单个网格 + Scene多部件网格，合并所有有效子网格）
    elif file_ext == ".stl":
        # 情况1：STL→Trimesh（单个网格，直接赋值）
        if isinstance(obj, trimesh.Trimesh):
            mesh = obj
            obj_type = "mesh"
        # 情况2：STL→Scene（多部件，合并所有有效子网格）
        elif isinstance(obj, trimesh.Scene):
            mesh = merge_scene_meshes(obj)
            obj_type = "mesh"
        # 情况3：STL文件解析为其他未知类型
        else:
            raise ValueError("STL文件无法识别为网格（trimesh.Trimesh）或场景（trimesh.Scene）")
    # 处理PLY格式（区分网格与纯点云，分别赋值）
    elif file_ext == ".ply":
        if isinstance(obj, trimesh.Trimesh):
            mesh = obj
            obj_type = "mesh"
        elif isinstance(obj, trimesh.PointCloud):
            point_cloud = obj
            obj_type = "point_cloud"
        else:
            raise ValueError("PLY文件无法识别为网格（trimesh.Trimesh）或纯点云（trimesh.PointCloud）")
    
    # 验证网格数据有效性并返回
    if obj_type == "mesh":
        if mesh is None:
            raise ValueError("网格对象加载/合并失败，返回None（文件可能损坏或格式不规范）")
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValueError("合并后的网格无有效顶点或面数据")
        print(f"加载成功：{file_path}（格式：{file_ext[1:].upper()}，类型：网格，顶点数：{len(mesh.vertices)}）")
        return mesh, file_ext, obj_type
    # 验证点云数据有效性并返回
    elif obj_type == "point_cloud":
        if point_cloud is None:
            raise ValueError("点云对象加载失败，返回None（文件可能损坏或格式不规范）")
        if len(point_cloud.vertices) == 0:
            raise ValueError("点云文件无有效顶点数据")
        print(f"加载成功：{file_path}（格式：{file_ext[1:].upper()}，类型：纯点云，顶点数：{len(point_cloud.vertices)}）")
        return point_cloud, file_ext, obj_type
    # 兜底：所有未匹配的情况，抛出明确异常
    else:
        raise ValueError(
            f"无法识别{file_ext.upper()}文件的对象类型，加载返回对象：{type(obj)}，"
            "文件可能损坏、格式不规范或超出支持范围"
        )

def get_bbox_center(obj):
    """计算对象包围盒中心（基于完整网格/点云，不再是单个子网格）"""
    bounds = obj.bounding_box.bounds
    return (bounds[0] + bounds[1]) / 2.0

def center_obj_by_bbox(obj):
    """将对象包围盒中心平移至坐标原点（基于完整模型）"""
    center = get_bbox_center(obj)
    # 高精度平移计算，避免精度丢失，转换回float32节省内存
    obj.vertices = (obj.vertices.astype(np.float64) - center).astype(np.float32)
    print(f"包围盒中心化完成：{center} → (0,0,0)")
    return obj

def uniform_scale_obj_to_match(target_obj, source_obj, fps_iterations=300):
    """基于FPS直径估计，对源对象进行均匀缩放以匹配目标对象尺寸（基于完整模型）"""
    # 提取目标/源对象的顶点数据，深拷贝避免修改原始数据，转换为高精度浮点数
    target_vertices = target_obj.vertices.copy().astype(np.float64)
    source_vertices = source_obj.vertices.copy().astype(np.float64)
    
    # 调用FPS算法，分别估计目标对象和源对象的点集直径（基于所有顶点）
    target_diameter = estimate_diameter_fps(target_vertices, iterations=fps_iterations)
    source_diameter = estimate_diameter_fps(source_vertices, iterations=fps_iterations)
    
    # 计算均匀缩放因子：目标直径 / 源直径（无除零保护，直接报错）
    uniform_scale = target_diameter / source_diameter
    # 应用缩放因子到源对象，高精度计算后转换回float32
    source_obj.vertices = (source_obj.vertices.astype(np.float64) * uniform_scale).astype(np.float32)
    
    # 打印缩放结果，便于调试
    print(f"均匀缩放完成（基于FPS直径估计）")
    print(f"  目标直径：{target_diameter:.6f} | 源缩放前直径：{source_diameter:.6f} | 缩放因子：{uniform_scale:.6f}")
    return source_obj, uniform_scale, target_diameter  # 返回目标直径，用于后续计算相对CD

def icp_rotate_align(target_obj, source_obj, max_iterations=1000):
    """执行ICP对齐（仅旋转和平移，不缩放），返回对齐后对象、变换矩阵、原始代价（保留初始逻辑无改动）"""
    # 提取目标/源对象的顶点数据，用于ICP匹配
    target_pts = target_obj.vertices
    source_pts = source_obj.vertices

    sample_n = 100000  # ICP匹配采样点数，平衡效率与精度
    # 目标对象采样：网格对象采用表面采样，点云对象采用随机采样
    if isinstance(target_obj, trimesh.Trimesh) and len(target_pts) > sample_n:
        target_pts = trimesh.sample.sample_surface(target_obj, sample_n)[0]
    elif isinstance(target_obj, trimesh.PointCloud) and len(target_pts) > sample_n:
        idx = np.random.choice(len(target_pts), sample_n, replace=False)
        target_pts = target_pts[idx]
    
    # 源对象采样：与目标对象采样逻辑一致，保证采样点数匹配
    if isinstance(source_obj, trimesh.Trimesh) and len(source_pts) > sample_n:
        source_pts = trimesh.sample.sample_surface(source_obj, sample_n)[0]
    elif isinstance(source_obj, trimesh.PointCloud) and len(source_pts) > sample_n:
        idx = np.random.choice(len(source_pts), sample_n, replace=False)
        source_pts = source_pts[idx]

    # 执行ICP对齐：仅求解旋转和平移，不求解缩放因子
    icp_result = trimesh.registration.icp(
        a=source_pts,
        b=target_pts,
        max_iterations=max_iterations,
        scale=False
    )

    # 提取ICP结果：变换矩阵和匹配代价
    transform = icp_result[0]
    cost = icp_result[1]

    # 处理代价数据：如果是数组则取均值，最终转换为绝对值保证非负
    if isinstance(cost, np.ndarray):
        cost = float(np.mean(cost))
    cost = abs(cost)

    # 将变换矩阵应用到源对象，完成对齐
    source_obj.apply_transform(transform)
    return source_obj, transform, cost

def final_bbox_center_align_to_target_original(source_obj, target_original_center):
    """
    修改后：将ICP阶段（原点对齐）的源对象，直接平移目标对象原始包围盒中心的偏移量
    逻辑：ICP已在原点完成对齐，只需整体平移target_original_center即可还原到目标原始位置
    """
    # 直接将源对象顶点平移目标原始中心的偏移量（ICP阶段源对象中心在原点）
    translation = target_original_center.astype(np.float64)
    source_obj.vertices = (source_obj.vertices.astype(np.float64) + translation).astype(np.float32)
    print(f"最终平移完成：ICP原点(0,0,0) → 目标原始中心{target_original_center}")
    return source_obj

def calculate_chamfer_distance(target_pts, source_pts):
    """
    计算两组点云的完整Chamfer Distance（CD，倒角距离）
    核心：双向最近邻平均距离之和（source→target + target→source），3D配准标准评估指标
    :param target_pts: 目标点云 (N, 3)
    :param source_pts: 源点云 (M, 3)
    :return: 完整CD值（双向平均距离之和）
    """
    # 转换为高精度浮点数，避免计算误差
    target_pts = target_pts.astype(np.float64)
    source_pts = source_pts.astype(np.float64)
    
    # 步骤1：计算 source→target 的单向平均最近邻距离
    kd_tree_target = KDTree(target_pts)
    dists_source_to_target, _ = kd_tree_target.query(source_pts, k=1)
    avg_dist_source_to_target = np.mean(dists_source_to_target)
    
    # 步骤2：计算 target→source 的单向平均最近邻距离
    kd_tree_source = KDTree(source_pts)
    dists_target_to_source, _ = kd_tree_source.query(target_pts, k=1)
    avg_dist_target_to_source = np.mean(dists_target_to_source)
    
    # 步骤3：完整CD = 双向平均距离之和
    chamfer_distance = avg_dist_source_to_target + avg_dist_target_to_source
    
    # 显式删除KDTree对象，提前释放内存（减少交互环境缓存压力）
    del kd_tree_target, kd_tree_source
    del dists_source_to_target, dists_target_to_source
    
    return float(chamfer_distance)

def calculate_point_cloud_error(target_pts, source_pts):
    """保留初始单向误差函数（兼容备份，主流程不再使用）"""
    # 构建目标点云的KD树，用于快速最近邻查询
    kd_tree = KDTree(target_pts)
    # 查询源点云中每个点在目标点云中的最近邻距离
    distances, _ = kd_tree.query(source_pts, k=1)
    # 计算平均距离，作为点云匹配误差
    avg_error = float(np.mean(distances))
    return avg_error

def save_3d_obj(obj, path, save_format, rel_cd):
    """
    保存3D对象，兼容低版本trimesh，STL以ASCII格式保存
    新增：文件名添加相对CD后缀（3位有效数字）
    """
    supported_formats = ["stl", "ply"]
    if save_format not in supported_formats:
        raise ValueError(f"不支持的保存格式：{save_format}")
    
    # 处理文件名：添加相对CD后缀（3位有效数字）
    dir_name = os.path.dirname(path)
    file_base = os.path.splitext(os.path.basename(path))[0]
    # 保留3位有效数字，格式化为_rel_cd_0.005（示例）
    cd_suffix = f"{rel_cd:.4g}"
    new_file_base = f"{cd_suffix}_{file_base}_aligned"
    new_path = os.path.join(dir_name, f"{new_file_base}.{save_format}")
    
    # 确保输出目录存在
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
    
    try:
        # 特殊处理：纯点云保存为STL（ASCII），通过凸包生成网格
        if isinstance(obj, trimesh.PointCloud) and save_format == "stl":
            print("提示：纯点云无法直接保存为STL，将通过凸包生成网格后以ASCII格式保存")
            hull_mesh = obj.convex_hull
            hull_mesh.export(new_path, file_type="stl_ascii")
            del hull_mesh
        # 常规保存：网格对象/点云对象
        else:
            if save_format == "stl":
                print(f"提示：将以ASCII格式保存STL文件（低版本trimesh兼容）")
                obj.export(new_path, file_type="stl_ascii")
            else:
                obj.export(new_path, file_type=save_format)
        
        print(f"已保存：{new_path}（格式：{save_format.upper()}，STL为ASCII格式）")
        return new_path
    finally:
        # 强制刷新文件缓冲区，确保文件写入完成并释放句柄
        import sys
        sys.stdout.flush()

def process_single_source(source_path, target_obj, target_original_center, target_original_vertices, target_diameter_base):
    """处理单个源文件的对齐流程（抽离为函数，便于批量调用）"""
    try:
        # 加载源文件
        source_obj, source_file_ext, source_obj_type = load_3d_model(source_path)
        
        # 中心化源对象
        source_obj = center_obj_by_bbox(source_obj)
        
        # 均匀缩放匹配目标尺寸
        source_obj, scale, _ = uniform_scale_obj_to_match(target_obj, source_obj, fps_iterations=300)
        
        # ICP旋转对齐
        source_obj, transform, icp_cost = icp_rotate_align(target_obj, source_obj, max_iterations=1000)
        
        # 计算ICP阶段CD
        target_pts_icp = target_obj.vertices
        source_pts_icp = source_obj.vertices
        sample_n = 100000
        if isinstance(target_obj, trimesh.Trimesh) and len(target_pts_icp) > sample_n:
            target_pts_icp = trimesh.sample.sample_surface(target_obj, sample_n)[0]
        elif isinstance(target_obj, trimesh.PointCloud) and len(target_pts_icp) > sample_n:
            idx = np.random.choice(len(target_pts_icp), sample_n, replace=False)
            target_pts_icp = target_pts_icp[idx]
        if isinstance(source_obj, trimesh.Trimesh) and len(source_pts_icp) > sample_n:
            source_pts_icp = trimesh.sample.sample_surface(source_obj, sample_n)[0]
        elif isinstance(source_obj, trimesh.PointCloud) and len(source_pts_icp) > sample_n:
            idx = np.random.choice(len(source_pts_icp), sample_n, replace=False)
            source_pts_icp = source_pts_icp[idx]
        icp_cd = calculate_chamfer_distance(target_pts_icp, source_pts_icp)
        icp_rel_cd = icp_cd / max(target_diameter_base, 1e-8)
        print(f"ICP完成，CD（倒角距离） = {icp_cd:.8f} | 相对CD = {icp_rel_cd:.8f}（CD/直径）")
        print(f"ICP变换矩阵：\n{transform}")
        
        # 最终平移对齐
        source_obj = final_bbox_center_align_to_target_original(source_obj, target_original_center)
        
        # 计算最终CD和相对CD
        target_pts_final = target_original_vertices
        source_pts_final = source_obj.vertices
        sample_n = 100000
        if len(target_pts_final) > sample_n:
            if isinstance(target_obj, trimesh.Trimesh):
                target_pts_final = trimesh.sample.sample_surface(
                    trimesh.Trimesh(vertices=target_pts_final, faces=target_obj.faces if target_obj_type=="mesh" else []), 
                    sample_n
                )[0]
            else:
                idx = np.random.choice(len(target_pts_final), sample_n, replace=False)
                target_pts_final = target_pts_final[idx]
        if len(source_pts_final) > sample_n:
            if isinstance(source_obj, trimesh.Trimesh):
                source_pts_final = trimesh.sample.sample_surface(source_obj, sample_n)[0]
            else:
                idx = np.random.choice(len(source_pts_final), sample_n, replace=False)
                source_pts_final = source_pts_final[idx]
        final_cd = calculate_chamfer_distance(target_pts_final.astype(np.float64), source_pts_final.astype(np.float64))
        final_rel_cd = final_cd / max(target_diameter_base, 1e-8)
        print(f"\n最终ICP结果：CD（倒角距离） = {final_cd:.8f} | 相对CD = {final_rel_cd:.8f}（CD/直径）")
        
        # 保存对齐后的文件（添加相对CD后缀）
        format_mapping = {".glb": "stl", ".stl": "stl", ".ply": "ply"}
        save_format = format_mapping[source_file_ext.lower()]
        out_path = save_3d_obj(source_obj, source_path, save_format, final_rel_cd)
        
        # 打印汇总信息
        print("\n" + "=" * 80)
        print(f"文件 {source_path} 对齐完成")
        print(f"缩放因子：{scale:.8f}")
        print(f"ICP原始CD（倒角距离）：{icp_cd:.8f} | 相对CD：{icp_rel_cd:.8f}")
        print(f"ICP最终CD（倒角距离）：{final_cd:.8f} | 相对CD：{final_rel_cd:.8f}")
        print(f"输入源文件格式：{source_file_ext[1:].upper()}")
        print(f"输入源文件类型：{source_obj_type}")
        print(f"输出文件：{out_path}")
        print("=" * 80 + "\n")
        
        return True
    except Exception as e:
        print(f"处理文件 {source_path} 失败：{e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 清理当前文件的资源
        gc.collect()

def main():
    """主流程：支持单个文件/文件夹批量处理，输出文件名添加相对CD后缀"""
    try:
        # 1. 选择目标文件
        target_path = select_target_file("选择【目标参考】3D文件")
        if not target_path:
            raise RuntimeError("未选择目标文件")
        
        # 加载目标文件并预处理
        target_obj, _, target_obj_type = load_3d_model(target_path)
        target_original_center = get_bbox_center(target_obj).copy()
        target_original_vertices = target_obj.vertices.copy()
        print(f"已保存目标原始包围盒中心：{target_original_center}")
        
        # 中心化目标对象（用于ICP对齐）
        target_obj = center_obj_by_bbox(target_obj)
        
        # 计算目标对象基准直径（用于相对CD计算）
        target_vertices_base = target_obj.vertices.copy().astype(np.float64)
        target_diameter_base = estimate_diameter_fps(target_vertices_base, iterations=300)
        
        # 2. 选择源路径（文件/文件夹）
        source_path = select_source_path("选择【源待对齐】")
        if not source_path:
            raise RuntimeError("未选择源文件/文件夹")
        
        # 3. 区分处理单个文件/文件夹
        if os.path.isfile(source_path):
            # 处理单个源文件
            print("\n===== 开始处理单个源文件 =====")
            process_single_source(source_path, target_obj, target_original_center, target_original_vertices, target_diameter_base)
        elif os.path.isdir(source_path):
            # 处理文件夹内所有支持的文件
            print("\n===== 开始批量处理文件夹内的文件 =====")
            # 遍历文件夹内所有.stl/.glb/.ply文件（仅当前目录，不递归）
            supported_exts = ["*.stl", "*.glb", "*.ply"]
            source_files = []
            for ext in supported_exts:
                source_files.extend(glob.glob(os.path.join(source_path, ext)))
            
            if not source_files:
                raise RuntimeError(f"文件夹 {source_path} 中未找到.stl/.glb/.ply文件")
            
            print(f"找到 {len(source_files)} 个待处理文件：")
            for f in source_files:
                print(f"  - {f}")
            
            # 逐个处理文件
            success_count = 0
            fail_count = 0
            for idx, file in enumerate(source_files, 1):
                print(f"\n【{idx}/{len(source_files)}】处理文件：{file}")
                if process_single_source(file, target_obj, target_original_center, target_original_vertices, target_diameter_base):
                    success_count += 1
                else:
                    fail_count += 1
            
            # 批量处理汇总
            print("\n===== 批量处理完成汇总 =====")
            print(f"总文件数：{len(source_files)}")
            print(f"成功：{success_count} | 失败：{fail_count}")
        
        print("\n所有处理完成！")
        
    except Exception as e:
        print(f"程序失败：{e}")
        import traceback
        traceback.print_exc()
    finally:
        # 最终资源清理
        gc.collect()

if __name__ == "__main__":
    main()