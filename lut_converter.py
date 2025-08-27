import os
import sys
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog


class LUTConverter:
    def __init__(self):
        self.supported_formats = ['.cube', '.csp', '.lut']

    def parse_cube(self, file_path):
        """解析CUBE格式的LUT文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        lines = content.split('\n')
        lut_data = []
        lut_size = 0
        lut_type = '3D'
        domain_min = [0, 0, 0]
        domain_max = [1, 1, 1]

        for line in lines:
            line = line.strip()
            if line.startswith('#') or not line:
                continue

            parts = line.split()
            if not parts:
                continue

            if parts[0].upper() == 'LUT_3D_SIZE':
                lut_size = int(parts[1])
                lut_type = '3D'
            elif parts[0].upper() == 'LUT_1D_SIZE':
                lut_size = int(parts[1])
                lut_type = '1D'
            elif parts[0].upper() == 'DOMAIN_MIN':
                domain_min = [float(x) for x in parts[1:4]]
            elif parts[0].upper() == 'DOMAIN_MAX':
                domain_max = [float(x) for x in parts[1:4]]
            elif len(parts) == 3:
                try:
                    lut_data.extend([float(x) for x in parts])
                except ValueError:
                    continue

        if not lut_size:
            if lut_type == '1D':
                lut_size = len(lut_data) // 3
            else:
                lut_size = int(round((len(lut_data) // 3) ** (1 / 3)))

        return {
            'type': lut_type,
            'size': lut_size,
            'data': lut_data,
            'min': domain_min,
            'max': domain_max
        }

    def parse_csp(self, file_path):
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        if not lines or lines[0] != 'CSPLUTV100':
            raise ValueError('不是有效的CSP文件(缺少 CSPLUTV100)')

        # 接下来通常是 1D 或 3D 关键字
        lut_type = lines[1]
        if lut_type not in ('1D', '3D'):
            raise ValueError(f'不支持的CSP类型: {lut_type}')

        # 逐行扫描出 DOMAIN_MIN/MAX 与 SIZE
        domain_min = [0.0, 0.0, 0.0]
        domain_max = [1.0, 1.0, 1.0]
        size = 0
        data_start = None

        for idx, ln in enumerate(lines[2:], start=2):
            up = ln.upper()
            if up.startswith('DOMAIN_MIN'):
                parts = ln.split()
                domain_min = list(map(float, parts[-3:]))
            elif up.startswith('DOMAIN_MAX'):
                parts = ln.split()
                domain_max = list(map(float, parts[-3:]))
            elif all(p.replace('.', '', 1).replace('-', '', 1).isdigit() for p in ln.split()) and len(ln.split()) == 1:
                # 单个数字行（尺寸）
                try:
                    size = int(float(ln))
                    data_start = idx + 1
                    break
                except:
                    pass

        if size <= 0 or data_start is None:
            raise ValueError('无法解析 CSP 尺寸')

        # 读取 RGB 三元组
        lut_data = []
        for ln in lines[data_start:]:
            parts = ln.split()
            if len(parts) == 3:
                try:
                    lut_data.extend(map(float, parts))
                except:
                    pass

        if not lut_data:
            raise ValueError('CSP 未找到数据')

        # 若未给 size，回推（保险）
        if lut_type == '1D' and size == 0:
            size = len(lut_data) // 3
        elif lut_type == '3D' and size == 0:
            size = int(round((len(lut_data) // 3) ** (1 / 3)))

        return {
            'type': lut_type,
            'size': size,
            'data': lut_data,
            'min': domain_min,
            'max': domain_max,
        }

    def lut_to_2d_3d_rgb8(self, lut):
        if lut['type'] == '1D':
            lut = self._lut_1d_to_3d(lut)

        size = lut['size']
        min_vals = lut['min']
        max_vals = lut['max']
        ranges = [max_vals[i] - min_vals[i] for i in range(3)]

        src = lut['data']  # 期望是按 r->g->b 的快到慢顺序
        data = np.zeros(len(src), dtype=np.uint8)

        # 正确的 r,g,b 三重循环（dx=r, dy=g, dz=b）
        for b in range(size):
            for g in range(size):
                for r in range(size):
                    s_off = (r + g * size + b * size * size) * 3
                    d_off = s_off  # 目标同样按 r->g->b 排列

                    # 归一化到 0..255（考虑 DOMAIN_MIN/MAX）
                    for i in range(3):
                        if ranges[i] != 0:
                            val = (src[s_off + i] - min_vals[i]) / ranges[i] * 255.0
                            data[d_off + i] = 0 if val < 0 else (255 if val > 255 else int(val))
                        else:
                            data[d_off + i] = 0

        return data, size

    def _lut_1d_to_3d(self, lut):
        # src: [r0,g0,b0, r1,g1,b1, ...] 长度为 3*N
        src = lut['data']
        N = len(src) // 3
        size = lut['size']

        # 先把 1D 规整/插值到目标 size
        resampled = []
        if N == size:
            resampled = src[:]  # 无需插值
        else:
            for i in range(size):
                if size == 1:
                    u = 0.0
                else:
                    u = i * (N - 1) / (size - 1)
                i0 = int(np.floor(u))
                i1 = int(np.ceil(u))
                t = u - i0
                i0 *= 3
                i1 *= 3
                # 防御
                i0 = max(0, min(3 * (N - 1), i0))
                i1 = max(0, min(3 * (N - 1), i1))

                for c in range(3):
                    v0 = src[i0 + c]
                    v1 = src[i1 + c]
                    resampled.append(v0 + (v1 - v0) * t)

        # 复制到 3D（按 r->g->b 的嵌套，b 最慢）
        data = []
        for _ in range(size * size):  # g、b 维度上的每一层都复用相同的 1D 曲线
            data.extend(resampled)

        return {
            'type': '3D',
            'size': size,
            'data': data,
            'min': lut['min'],
            'max': lut['max'],
        }

    def create_lut_image(self, lut_data, size, output_size=16):
        canvas_width = size * size
        canvas_height = size
        image_data = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

        for b in range(size):
            for g in range(size):
                for r in range(size):
                    idx = (r + g * size + b * size * size) * 3
                    r8 = int(lut_data[idx]) if idx + 2 < len(lut_data) else int(r / (size - 1) * 255)
                    g8 = int(lut_data[idx + 1]) if idx + 2 < len(lut_data) else int(g / (size - 1) * 255)
                    b8 = int(lut_data[idx + 2]) if idx + 2 < len(lut_data) else int(b / (size - 1) * 255)

                    x = b * size + r
                    y = g
                    image_data[y, x] = [r8, g8, b8]

        # 最近邻缩放到输出尺寸（保持 tile 形状）
        if output_size != size:
            img = Image.fromarray(image_data, mode='RGB')
            img = img.resize((output_size * output_size, output_size), Image.Resampling.NEAREST)
            return img
        else:
            return Image.fromarray(image_data, mode='RGB')

    def convert_file(self, input_path, output_path, size=16):
        """转换单个LUT文件"""
        try:
            file_ext = Path(input_path).suffix.lower()

            if file_ext == '.cube':
                lut = self.parse_cube(input_path)
            elif file_ext == '.csp':
                lut = self.parse_csp(input_path)
            else:
                raise ValueError(f'不支持的文件格式: {file_ext}')

            lut_data, lut_size = self.lut_to_2d_3d_rgb8(lut)
            image = self.create_lut_image(lut_data, lut_size, size)
            image.save(output_path, 'PNG')

            return True, f'成功转换: {Path(input_path).name} -> {Path(output_path).name}'

        except Exception as e:
            return False, f'转换失败 {Path(input_path).name}: {str(e)}'

    def batch_convert(self, input_dir, output_dir, size=16):
        """批量转换目录中的所有LUT文件"""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        results = []
        converted_count = 0
        failed_count = 0

        # 查找所有支持的LUT文件
        lut_files = []
        for ext in self.supported_formats:
            lut_files.extend(input_path.glob(f'*{ext}'))

        if not lut_files:
            return False, f'在目录 {input_dir} 中未找到支持的LUT文件'

        print(f'找到 {len(lut_files)} 个LUT文件，开始转换...')

        for lut_file in lut_files:
            output_file = output_path / f'{lut_file.stem}.png'
            success, message = self.convert_file(str(lut_file), str(output_file), size)

            if success:
                converted_count += 1
                print(f'✓ {message}')
            else:
                failed_count += 1
                print(f'✗ {message}')

            results.append((lut_file.name, success, message))

        summary = f'转换完成: {converted_count} 成功, {failed_count} 失败'
        print(f'\n{summary}')

        return True, summary


def main():
    parser = argparse.ArgumentParser(description='LUT到PNG转换器')
    parser.add_argument('--input', '-i', help='输入目录路径')
    parser.add_argument('--output', '-o', help='输出目录路径')
    parser.add_argument('--size', '-s', type=int, default=16, help='输出图像尺寸 (默认: 16)')
    parser.add_argument('--gui', action='store_true', help='启动图形界面')

    args = parser.parse_args()

    converter = LUTConverter()

    if args.gui or (not args.input and not args.output):
        # 启动图形界面
        root = tk.Tk()
        root.title('LUT到PNG转换器')
        root.geometry('500x400')

        # 输入目录选择
        tk.Label(root, text='输入目录:').pack(pady=5)
        input_var = tk.StringVar()
        input_entry = tk.Entry(root, textvariable=input_var, width=50)
        input_entry.pack(pady=5)

        def select_input():
            directory = filedialog.askdirectory(title='选择包含LUT文件的目录')
            if directory:
                input_var.set(directory)

        tk.Button(root, text='浏览...', command=select_input).pack(pady=5)

        # 输出目录选择
        tk.Label(root, text='输出目录:').pack(pady=5)
        output_var = tk.StringVar()
        output_entry = tk.Entry(root, textvariable=output_var, width=50)
        output_entry.pack(pady=5)

        def select_output():
            directory = filedialog.askdirectory(title='选择输出目录')
            if directory:
                output_var.set(directory)

        tk.Button(root, text='浏览...', command=select_output).pack(pady=5)

        # 尺寸选择
        tk.Label(root, text='输出图像尺寸:').pack(pady=5)
        size_var = tk.IntVar(value=16)
        size_spinbox = tk.Spinbox(root, from_=2, to=64, textvariable=size_var, width=10)
        size_spinbox.pack(pady=5)

        # 转换按钮
        def start_conversion():
            input_dir = input_var.get()
            output_dir = output_var.get()
            size = size_var.get()

            if not input_dir or not output_dir:
                messagebox.showerror('错误', '请选择输入和输出目录')
                return

            if not os.path.exists(input_dir):
                messagebox.showerror('错误', '输入目录不存在')
                return

            # 在新窗口中显示转换进度
            progress_window = tk.Toplevel(root)
            progress_window.title('转换进度')
            progress_window.geometry('400x300')

            progress_text = tk.Text(progress_window, height=15, width=50)
            progress_text.pack(pady=10, padx=10)

            def update_progress(message):
                progress_text.insert(tk.END, message + '\n')
                progress_text.see(tk.END)
                progress_window.update()

            # 重定向print输出到GUI
            import sys
            from io import StringIO

            old_stdout = sys.stdout
            string_buffer = StringIO()
            sys.stdout = string_buffer

            try:
                success, message = converter.batch_convert(input_dir, output_dir, size)
                if success:
                    messagebox.showinfo('完成', message)
                else:
                    messagebox.showerror('错误', message)
            finally:
                sys.stdout = old_stdout
                progress_text.insert(tk.END, string_buffer.getvalue())
                string_buffer.close()

        tk.Button(root, text='开始转换', command=start_conversion,
                  bg='#4CAF50', fg='white', font=('Arial', 12, 'bold')).pack(pady=20)

        root.mainloop()

    else:
        # 命令行模式
        if not args.input or not args.output:
            print('错误: 请提供输入和输出目录路径')
            parser.print_help()
            return

        success, message = converter.batch_convert(args.input, args.output, args.size)
        if not success:
            print(f'错误: {message}')
            sys.exit(1)


if __name__ == '__main__':
    main()