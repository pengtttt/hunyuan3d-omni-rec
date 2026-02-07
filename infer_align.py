import os
import glob
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import sys
import threading
import queue
import time
import tempfile
import shutil

import inference
import align

from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline


class _QueueWriter:
    def __init__(self, q):
        self.q = q

    def write(self, s):
        if not s:
            return
        self.q.put(s)

    def flush(self):
        return


def _list_images_in_dir(dir_path):
    image_extensions = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff"]
    files = []
    for ext in image_extensions:
        files.extend(glob.glob(os.path.join(dir_path, ext)))
    return sorted(files)


def _list_plys_in_dir(dir_path):
    return sorted(glob.glob(os.path.join(dir_path, "*.ply")))


def _smart_select_files_or_folder(parent, title, filetypes, multiple):
    if multiple:
        files = filedialog.askopenfilenames(parent=parent, title=title, filetypes=filetypes)
        files = list(files) if files else []
    else:
        file_path = filedialog.askopenfilename(parent=parent, title=title, filetypes=filetypes)
        files = [file_path] if file_path else []

    if files:
        return {"mode": "files", "path": "", "files": files}

    folder = filedialog.askdirectory(parent=parent, title=title)
    if folder:
        return {"mode": "folder", "path": folder, "files": []}

    return None


class InferAlignApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("infer_align")
        self.root.geometry("980x720")

        self._setup_style()

        self.log_queue = queue.Queue()
        self.stdout_original = sys.stdout
        self.stderr_original = sys.stderr

        self.images_selection = None
        self.plys_selection = None
        self.gt_path = ""
        self.do_postprocess = tk.BooleanVar(value=True)

        root_container = ttk.Frame(self.root, padding=12)
        root_container.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(root_container)
        top.pack(fill=tk.X, pady=(0, 10))

        btn_row = ttk.Frame(top)
        btn_row.pack(fill=tk.X)

        ttk.Button(btn_row, text="选择图片（文件/文件夹）", command=self.select_images, width=22).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="选择点云（文件/文件夹）", command=self.select_plys, width=22).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="选择GT（参考模型，可选）", command=self.select_gt, width=22).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="清除GT", command=self.clear_gt, width=10).pack(side=tk.LEFT, padx=(0, 16))

        ttk.Checkbutton(btn_row, text="后处理", variable=self.do_postprocess).pack(side=tk.LEFT, padx=(0, 16))
        self.run_btn = ttk.Button(btn_row, text="开始运行", command=self.run, width=12)
        self.run_btn.pack(side=tk.RIGHT)

        paths = ttk.Frame(top)
        paths.pack(fill=tk.X, pady=(10, 0))

        self.images_label = ttk.Label(paths, text="图片：未选择")
        self.images_label.pack(fill=tk.X, anchor="w")
        self.plys_label = ttk.Label(paths, text="点云：未选择")
        self.plys_label.pack(fill=tk.X, anchor="w")
        self.gt_label = ttk.Label(paths, text="GT：未选择（不选则只推理不对齐）")
        self.gt_label.pack(fill=tk.X, anchor="w")

        mid = ttk.Panedwindow(root_container, orient=tk.HORIZONTAL)
        mid.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        left = ttk.Frame(mid, padding=(0, 0, 8, 0))
        right = ttk.Frame(mid, padding=(8, 0, 0, 0))
        mid.add(left, weight=1)
        mid.add(right, weight=1)

        left_header = ttk.Frame(left)
        left_header.pack(fill=tk.X)
        ttk.Label(left_header, text="图片列表").pack(side=tk.LEFT)
        ttk.Button(left_header, text="删除所选", command=self.remove_selected_images, width=10).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(left_header, text="清空", command=self.clear_images, width=8).pack(side=tk.RIGHT)

        self.images_list = tk.Listbox(left, height=14, selectmode=tk.EXTENDED)
        self.images_list.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        img_scroll = ttk.Scrollbar(self.images_list, orient=tk.VERTICAL, command=self.images_list.yview)
        self.images_list.configure(yscrollcommand=img_scroll.set)
        img_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        right_header = ttk.Frame(right)
        right_header.pack(fill=tk.X)
        ttk.Label(right_header, text="点云列表").pack(side=tk.LEFT)
        ttk.Button(right_header, text="删除所选", command=self.remove_selected_plys, width=10).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(right_header, text="清空", command=self.clear_plys, width=8).pack(side=tk.RIGHT)

        self.plys_list = tk.Listbox(right, height=14, selectmode=tk.EXTENDED)
        self.plys_list.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        ply_scroll = ttk.Scrollbar(self.plys_list, orient=tk.VERTICAL, command=self.plys_list.yview)
        self.plys_list.configure(yscrollcommand=ply_scroll.set)
        ply_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        bottom = ttk.Frame(root_container)
        bottom.pack(fill=tk.BOTH, expand=True)

        ttk.Label(bottom, text="运行日志").pack(anchor="w")
        log_container = ttk.Frame(bottom)
        log_container.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.log_text = tk.Text(log_container, height=18, wrap="word")
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll = ttk.Scrollbar(log_container, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.root.after(80, self._poll_logs)

    def _setup_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        default_font = ("Segoe UI", 10)
        self.root.option_add("*Font", default_font)
        style.configure("TButton", padding=(10, 6))
        style.configure("TCheckbutton", padding=(6, 4))
        style.configure("TLabel", padding=(2, 2))

    def _poll_logs(self):
        while True:
            try:
                s = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self.log_text.insert(tk.END, s)
            self.log_text.see(tk.END)
        self.root.after(80, self._poll_logs)

    def _set_status(self, title, msg):
        self.log_queue.put(f"\n[{title}] {msg}\n")

    def _update_labels(self):
        if self.images_selection and self.images_selection.get("files"):
            if self.images_selection.get("path"):
                self.images_label.config(text=f"图片：{self.images_selection['path']}（{len(self.images_selection['files'])} 个）")
            else:
                self.images_label.config(text=f"图片：已选择 {len(self.images_selection['files'])} 个文件")
        else:
            self.images_label.config(text="图片：未选择")

        if self.plys_selection and self.plys_selection.get("files"):
            if self.plys_selection.get("path"):
                self.plys_label.config(text=f"点云：{self.plys_selection['path']}（{len(self.plys_selection['files'])} 个）")
            else:
                self.plys_label.config(text=f"点云：已选择 {len(self.plys_selection['files'])} 个文件")
        else:
            self.plys_label.config(text="点云：未选择")

        if self.gt_path:
            self.gt_label.config(text=f"GT：{self.gt_path}")
        else:
            self.gt_label.config(text="GT：未选择（不选则只推理不对齐）")

    def select_images(self):
        sel = _smart_select_files_or_folder(
            self.root,
            "选择图片（先选文件；取消则选文件夹）",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("All files", "*.*")],
            multiple=True,
        )
        if not sel:
            return
        if sel["mode"] == "folder":
            files = _list_images_in_dir(sel["path"])
            sel["files"] = files
        else:
            files = [p for p in sel["files"] if os.path.isfile(p)]
            sel["files"] = files
        self.images_selection = sel
        self.images_list.delete(0, tk.END)
        for f in sel["files"]:
            self.images_list.insert(tk.END, f)
        self._update_labels()

    def select_plys(self):
        sel = _smart_select_files_or_folder(
            self.root,
            "选择点云（先选文件；取消则选文件夹）",
            filetypes=[("PLY", "*.ply"), ("All files", "*.*")],
            multiple=True,
        )
        if not sel:
            return
        if sel["mode"] == "folder":
            files = _list_plys_in_dir(sel["path"])
            sel["files"] = files
        else:
            files = [p for p in sel["files"] if os.path.isfile(p) and p.lower().endswith(".ply")]
            sel["files"] = files
        self.plys_selection = sel
        self.plys_list.delete(0, tk.END)
        for f in sel["files"]:
            self.plys_list.insert(tk.END, f)
        self._update_labels()

    def select_gt(self):
        path = filedialog.askopenfilename(
            title="选择GT（参考模型，可选）",
            filetypes=[
                ("3D模型/点云文件", "*.stl *.glb *.ply"),
                ("STL网格文件", "*.stl"),
                ("GLB网格文件", "*.glb"),
                ("PLY文件", "*.ply"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        self.gt_path = path
        self._update_labels()

    def clear_gt(self):
        self.gt_path = ""
        self._update_labels()

    def clear_images(self):
        self.images_selection = None
        self.images_list.delete(0, tk.END)
        self._update_labels()

    def clear_plys(self):
        self.plys_selection = None
        self.plys_list.delete(0, tk.END)
        self._update_labels()

    def remove_selected_images(self):
        if not self.images_selection or not self.images_selection.get("files"):
            return
        indices = list(self.images_list.curselection())
        if not indices:
            return
        remaining = [p for i, p in enumerate(self.images_selection["files"]) if i not in set(indices)]
        if remaining:
            self.images_selection["mode"] = "files"
            self.images_selection["path"] = ""
            self.images_selection["files"] = remaining
        else:
            self.images_selection = None
        self.images_list.delete(0, tk.END)
        if self.images_selection:
            for f in self.images_selection["files"]:
                self.images_list.insert(tk.END, f)
        self._update_labels()

    def remove_selected_plys(self):
        if not self.plys_selection or not self.plys_selection.get("files"):
            return
        indices = list(self.plys_list.curselection())
        if not indices:
            return
        remaining = [p for i, p in enumerate(self.plys_selection["files"]) if i not in set(indices)]
        if remaining:
            self.plys_selection["mode"] = "files"
            self.plys_selection["path"] = ""
            self.plys_selection["files"] = remaining
        else:
            self.plys_selection = None
        self.plys_list.delete(0, tk.END)
        if self.plys_selection:
            for f in self.plys_selection["files"]:
                self.plys_list.insert(tk.END, f)
        self._update_labels()

    def run(self):
        if not self.images_selection or not self.images_selection.get("files"):
            messagebox.showwarning("缺少输入", "请先选择图片（文件或文件夹）。")
            return
        if not self.plys_selection or not self.plys_selection.get("files"):
            messagebox.showwarning("缺少输入", "请先选择点云（文件或文件夹）。")
            return

        self.run_btn.config(state=tk.DISABLED)
        t = threading.Thread(target=self._run_worker, daemon=True)
        t.start()

    def _anchor_parent_dir(self):
        if self.images_selection["mode"] == "folder":
            images_dir = self.images_selection["path"]
            return os.path.dirname(os.path.abspath(images_dir))
        first = self.images_selection["files"][0]
        images_dir = os.path.dirname(os.path.abspath(first))
        return os.path.dirname(images_dir)

    def _prepare_infer_dirs(self):
        anchor_parent = self._anchor_parent_dir()

        imgs_dir = None
        tmp_imgs_dir = None
        if self.images_selection["mode"] == "folder":
            imgs_dir = self.images_selection["path"]
        else:
            tmp_imgs_dir = tempfile.mkdtemp(prefix="infer_align_imgs_", dir=anchor_parent)
            for f in self.images_selection["files"]:
                shutil.copy2(f, os.path.join(tmp_imgs_dir, os.path.basename(f)))
            imgs_dir = tmp_imgs_dir

        plys_dir = None
        tmp_plys_dir = None
        if self.plys_selection["mode"] == "folder":
            plys_dir = self.plys_selection["path"]
        else:
            tmp_plys_dir = tempfile.mkdtemp(prefix="infer_align_plys_", dir=anchor_parent)
            for f in self.plys_selection["files"]:
                shutil.copy2(f, os.path.join(tmp_plys_dir, os.path.basename(f)))
            plys_dir = tmp_plys_dir

        return imgs_dir, plys_dir, tmp_imgs_dir, tmp_plys_dir, anchor_parent

    def _run_worker(self):
        sys.stdout = _QueueWriter(self.log_queue)
        sys.stderr = _QueueWriter(self.log_queue)
        tmp_imgs_dir = None
        tmp_plys_dir = None
        try:
            imgs_dir, plys_dir, tmp_imgs_dir, tmp_plys_dir, anchor_parent = self._prepare_infer_dirs()
            do_postprocess = bool(self.do_postprocess.get())

            result_dir = os.path.join(anchor_parent, "result")
            existing = set(glob.glob(os.path.join(result_dir, "*.glb"))) if os.path.isdir(result_dir) else set()
            start_time = time.time()

            self._set_status("加载模型", "开始加载推理管线")
            repo_id = os.getcwd()
            pipeline = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(repo_id, fast_decode=False)

            self._set_status("推理", f"开始推理：imgs={imgs_dir} plys={plys_dir} postprocess={do_postprocess}")
            inference.infer_point(pipeline, imgs_dir, plys_dir, do_postprocess)

            after = set(glob.glob(os.path.join(result_dir, "*.glb"))) if os.path.isdir(result_dir) else set()
            new_files = sorted(list(after - existing), key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0)
            if not new_files:
                candidates = []
                for p in after:
                    try:
                        if os.path.getmtime(p) >= start_time - 2:
                            candidates.append(p)
                    except OSError:
                        pass
                new_files = sorted(candidates, key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0)

            if not new_files:
                self._set_status("结束", f"未找到新的 .glb 推理结果：{result_dir}")
                self.root.after(0, lambda: messagebox.showwarning("未找到推理结果", f"目录中未找到新的 .glb 文件：\n{result_dir}"))
                return

            if not self.gt_path:
                self._set_status("完成", f"推理完成（未选择GT，跳过对齐），输出目录：{result_dir}")
                self.root.after(0, lambda: messagebox.showinfo("完成", f"推理完成（未选择GT，已跳过对齐）。\n输出目录：{result_dir}"))
                return

            self._set_status("对齐准备", f"加载GT：{self.gt_path}")
            target_obj, _, _ = align.load_3d_model(self.gt_path)
            target_original_center = align.get_bbox_center(target_obj).copy()
            target_original_vertices = target_obj.vertices.copy()
            target_obj = align.center_obj_by_bbox(target_obj)
            target_vertices_base = target_obj.vertices.copy()
            target_diameter_base = align.estimate_diameter_fps(target_vertices_base, iterations=300)

            success_count = 0
            fail_count = 0
            for idx, source_path in enumerate(new_files, 1):
                print(f"\n【{idx}/{len(new_files)}】对齐文件：{source_path}")
                ok = align.process_single_source(
                    source_path,
                    target_obj,
                    target_original_center,
                    target_original_vertices,
                    target_diameter_base,
                )
                if ok:
                    success_count += 1
                else:
                    fail_count += 1

            self._set_status("完成", f"推理+对齐完成：成功 {success_count}，失败 {fail_count}，输出目录：{result_dir}")
            self.root.after(0, lambda: messagebox.showinfo("完成", f"推理+对齐完成。\n成功：{success_count}\n失败：{fail_count}\n输出目录：{result_dir}"))
        except Exception as e:
            self._set_status("错误", str(e))
            self.root.after(0, lambda: messagebox.showerror("运行失败", str(e)))
        finally:
            if tmp_imgs_dir and os.path.isdir(tmp_imgs_dir):
                shutil.rmtree(tmp_imgs_dir, ignore_errors=True)
            if tmp_plys_dir and os.path.isdir(tmp_plys_dir):
                shutil.rmtree(tmp_plys_dir, ignore_errors=True)
            sys.stdout = self.stdout_original
            sys.stderr = self.stderr_original
            self.root.after(0, lambda: self.run_btn.config(state=tk.NORMAL))

    def start(self):
        self.root.mainloop()


def main():
    InferAlignApp().start()


if __name__ == "__main__":
    main()
