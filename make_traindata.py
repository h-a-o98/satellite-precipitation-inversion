"""
从数据集中提取站点集合的数据，组合成训练/验证集
"""

import os
import sys
import time
import numpy as np
from glob import glob
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict
from datetime import datetime

SATELLITE_PERCENTILES = {
    0: (1129.16, 1344.28),
    1: (762.13, 1052.11),
    2: (701.58, 875.39),
    3: (506.84, 565.62),
    4: (456.55, 528.54),
    5: (94.33, 415.42),
    6: (251.21, 316.40),
    7: (250.68, 316.42),
    8: (212.68, 252.06),
    9: (213.24, 264.20),
    10: (215.02, 300.26),
    11: (212.68, 303.62),
    12: (210.59, 304.17),
    13: (213.38, 266.26)
}

CHANNEL_DIFFS = [
    (8, 11),
    (9, 11),
    (8, 9),
    (11, 12),
    (10, 11),
    (13, 12)
]

def normalize_satellite_data(sat_data):
    """
    归一化卫星数据并添加通道差
    
    Args:
        sat_data: numpy数组，形状为 [14, H, W] 的卫星数据
    
    Returns:
        normalized_data: numpy数组，形状为 [20, H, W]
                        前14个通道是归一化后的原始通道
                        后6个通道是通道差
    """
    if sat_data is None or sat_data.shape[0] != 14:
        return None
    
    normalized = sat_data.copy()
    H, W = sat_data.shape[1], sat_data.shape[2]
    
    for c in range(14):
        q1, q99 = SATELLITE_PERCENTILES[c]
        channel_data = normalized[c]
        clipped = np.clip(channel_data, q1, q99)
        normalized[c] = (clipped - q1) / (q99 - q1 + 1e-8)
    
    channel_diffs = []
    for ch1, ch2 in CHANNEL_DIFFS:
        diff = normalized[ch1] - normalized[ch2]
        channel_diffs.append(diff)
    
    if channel_diffs:
        channel_diffs = np.stack(channel_diffs, axis=0)
        result = np.concatenate([normalized, channel_diffs], axis=0)
    else:
        result = normalized
    
    return result


def normalize_dem_data(dem_data, dem_min=0, dem_max=5000):
    """
    归一化DEM数据
    
    Args:
        dem_data: numpy数组，形状为 [1, H, W] 的DEM数据
        dem_min: 最小值，默认0
        dem_max: 最大值，默认5000
    
    Returns:
        normalized_data: numpy数组，形状为 [1, H, W]，归一化到 [0, 1] 范围
    """
    if dem_data is None:
        return None
    
    dem_data = np.asarray(dem_data)
    normalized = dem_data.copy()
    clipped = np.clip(normalized, dem_min, dem_max)
    normalized = (clipped - dem_min) / (dem_max - dem_min + 1e-8)
    
    return normalized


def build_meta_raw_vector(month, hour, lon, lat, elevation):
    """
    构建站点-时刻级背景条件向量 meta_raw，用于MetaEncoder
    
    Args:
        month: 月份，范围 [1, 12]
        hour: 小时，范围 [0, 23]
        lon: 经度，中国区域范围 [70, 135]
        lat: 纬度，中国区域范围 [15, 55]
        elevation: 海拔高度（单位：米），范围 [0, 6000]
    
    Returns:
        meta_raw: numpy数组，形状为 (7,)，dtype=float32
                  向量顺序：月份正弦/余弦、小时正弦/余弦、经度/纬度/海拔归一化值
    """
    month = float(month)
    hour = float(hour)
    lon = float(lon)
    lat = float(lat)
    elevation = float(elevation)
    
    month_sin = np.sin(2 * np.pi * month / 12.0)
    month_cos = np.cos(2 * np.pi * month / 12.0)
    
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)
    
    lon_norm = (lon - 70.0) / (135.0 - 70.0)
    lon_norm = np.clip(lon_norm, 0.0, 1.0)
    
    lat_norm = (lat - 15.0) / (55.0 - 15.0)
    lat_norm = np.clip(lat_norm, 0.0, 1.0)
    
    elev_clipped = np.clip(elevation, 0.0, 6000.0)
    elev_norm = elev_clipped / 6000.0
    
    meta_raw = np.array([
        month_sin,
        month_cos,
        hour_sin,
        hour_cos,
        lon_norm,
        lat_norm,
        elev_norm
    ], dtype=np.float32)
    
    return meta_raw


def process_sample_data(sample):
    """
    处理单个样本的数据，生成所需的数据格式
    
    Args:
        sample: 原始样本字典
    
    Returns:
        processed_sample: 处理后的样本字典，包含：
            - x0_9, x1_9, x0_15, x1_15, x0_21, x1_21: 归一化后的20通道卫星数据
            - dem_9, dem_15, dem_21: 归一化后的DEM数据
            - meta_raw: 7维背景条件向量
            - pre_1h: 原始降水量（mm）
            - bin_class: 二分类标签（0/1），阈值0.1mm
            - cls_class: 多分类标签（0-4）
            如果降水量 >= 300mm，返回None（舍弃该样本）
    """
    pre_1h = sample.get('pre_1h', 0.0)
    if isinstance(pre_1h, np.ndarray):
        pre_1h = float(pre_1h.item())
    else:
        pre_1h = float(pre_1h)
    
    if pre_1h >= 300.0:
        return None
    
    processed = {}
    
    sat_keys = {
        'x0_9': 'sat_t0_s9',
        'x1_9': 'sat_t1_s9',
        'x0_15': 'sat_t0_s15',
        'x1_15': 'sat_t1_s15',
        'x0_21': 'sat_t0_s21',
        'x1_21': 'sat_t1_s21'
    }
    
    for output_key, input_key in sat_keys.items():
        sat_data = sample.get(input_key)
        if sat_data is not None:
            sat_data = np.asarray(sat_data)
            if sat_data.ndim == 3 and sat_data.shape[0] == 14:
                processed[output_key] = normalize_satellite_data(sat_data)
            else:
                processed[output_key] = None
        else:
            processed[output_key] = None
    
    dem_keys = {
        'dem_9': 'dem_s9',
        'dem_15': 'dem_s15',
        'dem_21': 'dem_s21'
    }
    
    for output_key, input_key in dem_keys.items():
        dem_data = sample.get(input_key)
        if dem_data is not None:
            processed[output_key] = normalize_dem_data(dem_data, dem_min=0, dem_max=5000)
        else:
            processed[output_key] = None
    
    month = sample.get('month', 1)
    hour = sample.get('hour', 0)
    lon = sample.get('lon', 100.0)
    lat = sample.get('lat', 35.0)
    elevation = sample.get('altitude', 0.0)
    
    if isinstance(month, np.ndarray):
        month = int(month.item())
    else:
        month = int(month)
    
    if isinstance(hour, np.ndarray):
        hour = int(hour.item())
    else:
        hour = int(hour)
    
    if isinstance(lon, np.ndarray):
        lon = float(lon.item())
    else:
        lon = float(lon)
    
    if isinstance(lat, np.ndarray):
        lat = float(lat.item())
    else:
        lat = float(lat)
    
    if isinstance(elevation, np.ndarray):
        elevation = float(elevation.item())
    else:
        elevation = float(elevation)
    
    processed['meta_raw'] = build_meta_raw_vector(
        month=month,
        hour=hour,
        lon=lon,
        lat=lat,
        elevation=elevation
    )
    
    processed['pre_1h'] = pre_1h
    processed['bin_class'] = 1 if pre_1h >= 0.1 else 0
    
    bins = [0, 0.1, 3.0, 8.0, 20.0, float('inf')]
    cls_class = 0
    for i in range(len(bins) - 1):
        if bins[i] <= pre_1h < bins[i + 1]:
            cls_class = i
            break
    processed['cls_class'] = cls_class
    
    processed['time'] = sample.get('datetime_str', sample.get('time_key', ''))
    processed['lon'] = lon
    processed['lat'] = lat
    processed['elevation'] = elevation
    
    processed['meta_info'] = {
        'station_id': sample.get('station_id'),
        'lon': lon,
        'lat': lat,
        'altitude': elevation,
        'precipitation': pre_1h,
        'time_key': sample.get('time_key'),
        'datetime_str': sample.get('datetime_str'),
        'month': month,
        'hour': hour,
        'source_file': sample.get('source_file'),
        'bin_class': processed['bin_class'],
        'cls_class': processed['cls_class']
    }
    
    return processed


def extract_multiple_sets_from_dataset(
    dataset_dir: str,
    station_files: dict,
    output_files: dict = None
):
    """
    一次遍历所有数据集文件，同时提取两个站点集合的数据
    
    Args:
        dataset_dir: 数据集目录路径
        station_files: 字典，格式为 {输出文件名前缀: 站点文件路径}
        output_files: 字典，指定输出文件路径（可选，默认根据station_files生成）
    
    Returns:
        字典，包含所有提取的数据集 {输出文件名前缀: 数据字典}
    """
    print("=" * 90)
    print("一次遍历提取多个站点集合的数据")
    print("=" * 90)
    
    station_sets = {}
    all_station_ids = set()
    
    for output_prefix, station_file in station_files.items():
        if not os.path.exists(station_file):
            print(f"警告: 站点文件不存在: {station_file}，跳过")
            continue
        
        stations_arr = np.load(station_file, allow_pickle=True)
        if isinstance(stations_arr, np.ndarray) and stations_arr.dtype == object:
            stations = stations_arr.item()
        else:
            stations = stations_arr
        
        station_ids = set(str(sid) for sid in stations.keys())
        station_sets[output_prefix] = station_ids
        all_station_ids.update(station_ids)
        
        print(f"\n{output_prefix}:")
        print(f"  站点文件: {station_file}")
        print(f"  站点数: {len(station_ids)}")
    
    if not station_sets:
        raise ValueError("没有有效的站点文件")
    
    print(f"\n总站点数（去重后）: {len(all_station_ids)}")
    
    all_dataset_files = sorted(glob(os.path.join(dataset_dir, "*.npy")))
    if len(all_dataset_files) == 0:
        raise FileNotFoundError(f"数据集目录中没有找到npy文件: {dataset_dir}")
    
    dataset_files = []
    for file_path in all_dataset_files:
        file_name = os.path.basename(file_path)
        if len(file_name) >= 6 and file_name[:6].isdigit():
            year_month = int(file_name[:6])
            year = year_month // 100
            if year == 2021:
                dataset_files.append(file_path)
    
    print(f"\n总文件数: {len(all_dataset_files)}")
    print(f"2021年文件数: {len(dataset_files)}")
    print(f"数据集目录: {dataset_dir}")
    
    if output_files is None:
        output_files = {}
    
    output_dir = os.environ.get('TRAINDATA_OUTPUT_DIR', 'data/traindata')
    os.makedirs(output_dir, exist_ok=True)
    
    all_data = {}
    for prefix in station_sets.keys():
        all_data[prefix] = OrderedDict()
    
    total_extracted = {prefix: 0 for prefix in station_sets.keys()}
    total_checked = 0
    total_filtered = 0
    total_zero_skipped = 0
    
    zero_precip_counter = [0]
    
    def save_all_data(prefix):
        """保存所有数据到单个NPY文件"""
        import time
        data = all_data[prefix]
        
        if len(data) == 0:
            return
        
        if prefix in output_files:
            base_name = os.path.splitext(output_files[prefix])[0]
        else:
            base_name = prefix
        output_file = os.path.join(output_dir, f"{base_name}.npy")
        
        save_start = time.time()
        try:
            total_samples = sum(len(samples) for samples in data.values())
            total_stations = len(data)
            
            print(f"\n[保存进度] 正在保存 {prefix}...")
            print(f"  - 站点数: {total_stations}, 样本数: {total_samples}")
            
            np.save(output_file, data)
            save_time = time.time() - save_start
            
            file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            
            print(f"  ✓ 保存完成: 文件={file_size_mb:.2f}MB, 耗时={save_time:.2f}秒")
        except Exception as e:
            print(f"  ✗ 错误: 保存文件失败 {output_file}: {e}")
            raise
    
    print("\n" + "="*80)
    print("开始处理数据集文件")
    print("="*80)
    print(f"保存策略: 所有数据累积到一个文件中")
    print(f"年份过滤: 只处理2021年的数据")
    print(f"0降水过滤: 只保存50%的0降水样本")
    print(f"总文件数: {len(dataset_files)}")
    print("="*80)
    
    file_count = 0
    last_progress_time = time.time()
    PROGRESS_INTERVAL = 50
    
    for file_path in tqdm(dataset_files, desc="[读取进度] 处理文件", unit="file", ncols=100):
        try:
            arr = np.load(file_path, allow_pickle=True)
            
            if isinstance(arr, np.ndarray) and arr.dtype == object:
                data_dict = arr.item()
            else:
                data_dict = arr
            
            if not isinstance(data_dict, dict):
                continue
            
            file_name = os.path.basename(file_path)
            
            for station_id, sample in data_dict.items():
                total_checked += 1
                
                station_id_str = str(station_id)
                
                matched_prefixes = []
                for prefix, station_ids in station_sets.items():
                    if station_id_str in station_ids:
                        matched_prefixes.append(prefix)
                
                if len(matched_prefixes) == 0:
                    continue
                
                sample_with_time = sample.copy()
                sample_with_time['source_file'] = file_name
                
                pre_1h_raw = sample_with_time.get('pre_1h', 0.0)
                if isinstance(pre_1h_raw, np.ndarray):
                    pre_1h_raw = float(pre_1h_raw.item())
                else:
                    pre_1h_raw = float(pre_1h_raw)
                
                if pre_1h_raw == 0.0:
                    zero_precip_counter[0] += 1
                    if zero_precip_counter[0] % 2 != 0:
                        total_zero_skipped += 1
                        continue
                
                processed_sample = process_sample_data(sample_with_time)
                
                if processed_sample is None:
                    total_filtered += 1
                    continue
                
                for matched_prefix in matched_prefixes:
                    if station_id not in all_data[matched_prefix]:
                        all_data[matched_prefix][station_id] = []
                    
                    all_data[matched_prefix][station_id].append(processed_sample)
                    total_extracted[matched_prefix] += 1
            
            file_count += 1
            
            current_time = time.time()
            if file_count % PROGRESS_INTERVAL == 0 or (current_time - last_progress_time) > 60:
                elapsed_time = current_time - last_progress_time
                print(f"\n[读取进度] 已处理 {file_count}/{len(dataset_files)} 个文件 "
                      f"({file_count/len(dataset_files)*100:.1f}%), "
                      f"耗时 {elapsed_time:.1f}秒, "
                      f"平均速度 {file_count/elapsed_time:.1f} 文件/秒")
                print(f"  已提取样本数: {sum(total_extracted.values())}")
                print(f"  0降水跳过样本数: {total_zero_skipped}")
                last_progress_time = current_time
            
        except Exception as e:
            print(f"\n警告: 处理文件 {os.path.basename(file_path)} 时出错: {e}")
            continue
    
    print(f"\n{'='*80}")
    print(f"[最终保存] 保存所有数据到单个文件")
    print(f"  已处理文件数: {file_count}/{len(dataset_files)} (100%)")
    print(f"{'='*80}")
    
    saved_count = 0
    for prefix in station_sets.keys():
        if len(all_data[prefix]) > 0:
            save_all_data(prefix)
            saved_count += 1
    
    print(f"\n[最终保存] 完成！共保存 {saved_count} 个文件")
    print(f"{'='*80}")
    
    print(f"\n提取完成:")
    print(f"  检查的样本数: {total_checked}")
    print(f"  过滤的样本数（降水量>=300mm）: {total_filtered}")
    print(f"  跳过的0降水样本数（只保存50%）: {total_zero_skipped}")
    
    saved_files = {}
    for prefix in station_sets.keys():
        if prefix in output_files:
            base_name = os.path.splitext(output_files[prefix])[0]
        else:
            base_name = prefix
        
        output_file = os.path.join(output_dir, f"{base_name}.npy")
        
        print(f"\n  {prefix}:")
        
        if os.path.exists(output_file):
            try:
                final_data = np.load(output_file, allow_pickle=True)
                if isinstance(final_data, np.ndarray) and final_data.dtype == object:
                    final_data = final_data.item()
                else:
                    final_data = final_data if isinstance(final_data, dict) else {}
                
                file_size = os.path.getsize(output_file) / 1024 / 1024
                total_samples = sum(len(samples) for samples in final_data.values())
                total_stations = len(final_data)
                
                print(f"    文件: {output_file}")
                print(f"    文件大小: {file_size:.2f}MB")
                print(f"    站点数: {total_stations}")
                print(f"    样本数: {total_samples}")
                
                saved_files[prefix] = output_file
            except Exception as e:
                print(f"    警告: 无法读取文件 {output_file}: {e}")
        else:
            print(f"    警告: 文件不存在 {output_file}")
    
    print("=" * 90)
    
    return all_data


def main():
    """主函数"""
    dataset_dir = os.environ.get('DATASET_DIR', '')
    if not dataset_dir:
        raise ValueError("请设置环境变量DATASET_DIR，指向数据集目录")
    
    project_root = Path(__file__).parent
    data_dir = project_root / 'data'
    
    station_files = {
        'valid_data_15_3°_50%': str(data_dir / 'valid_15_3°_station.npy')
    }
    
    try:
        all_data = extract_multiple_sets_from_dataset(
            dataset_dir=dataset_dir,
            station_files=station_files,
            output_files=None
        )
        
        print(f"\n✓ 处理完成！")
        for prefix, data_dict in all_data.items():
            total_samples = sum(len(samples) for samples in data_dict.values())
            print(f"  {prefix}: {len(data_dict)} 个站点, {total_samples} 个样本")
        
    except Exception as e:
        print(f"❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
