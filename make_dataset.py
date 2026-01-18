"""
数据集制作脚本
从自动站JSON文件和卫星HDF文件中提取数据，生成训练数据集
"""

import os
import sys
import json
import numpy as np
from glob import glob
from tqdm import tqdm
from datetime import datetime, timedelta
import random
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from collections import OrderedDict

os.environ['PYTHONIOENCODING'] = 'utf-8'
if 'LANG' not in os.environ:
    os.environ['LANG'] = 'en_US.UTF-8'
if 'LC_ALL' not in os.environ:
    os.environ['LC_ALL'] = 'en_US.UTF-8'

def is_in_screen_or_tmux():
    """检测是否在screen或tmux中运行"""
    return 'STY' in os.environ or 'TMUX' in os.environ

USE_TQDM = True

def simple_progress(iterable, desc="", total=None, unit=""):
    """简单的进度显示，带ASCII进度条"""
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None
    
    count = 0
    last_print = 0
    print_interval = max(1, total // 50) if total else 1
    bar_width = 40
    
    for item in iterable:
        yield item
        count += 1
        
        if total and (count - last_print >= print_interval or count == total):
            percent = (count / total) * 100
            filled = int(bar_width * count / total)
            bar = '=' * filled + '-' * (bar_width - filled)
            
            if unit:
                print(f"\r{desc}: [{bar}] {count}/{total} {unit} ({percent:.1f}%)", end='', flush=True)
            else:
                print(f"\r{desc}: [{bar}] {count}/{total} ({percent:.1f}%)", end='', flush=True)
            last_print = count
    
    if total:
        print()

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import tools.data_processing_utils as utils
from scipy.ndimage import uniform_filter

_dem_data = None
_dem_lon_1d = None
_dem_lat_1d = None
_satellite_cache = OrderedDict()
_max_cache_size = 10


def load_dem_data(dem_dir=None):
    """
    加载DEM数据（从npy文件）
    
    Args:
        dem_dir: DEM文件所在目录，如果为None则使用默认路径（tools目录）
    
    Returns:
        tuple: (dem_data, lon_1d, lat_1d)
    """
    global _dem_data, _dem_lon_1d, _dem_lat_1d
    
    if _dem_data is not None:
        print("  [DEM] DEM数据已加载，跳过重复加载")
        return _dem_data, _dem_lon_1d, _dem_lat_1d
    
    print("  [DEM] 开始加载DEM数据...")
    if dem_dir is None:
        dem_dir = Path(__file__).parent.parent / 'tools'
    
    dem_file = Path(dem_dir) / 'china_dem_0.04deg.npy'
    lon_file = Path(dem_dir) / 'china_dem_lon_1d_0.04deg.npy'
    lat_file = Path(dem_dir) / 'china_dem_lat_1d_0.04deg.npy'
    
    print(f"  [DEM] DEM文件路径: {dem_file}")
    if not dem_file.exists():
        raise FileNotFoundError(f"DEM文件不存在: {dem_file}")
    
    print("  [DEM] 正在读取DEM高程数据...")
    _dem_data = np.load(dem_file)
    print("  [DEM] 正在读取经度数组...")
    _dem_lon_1d = np.load(lon_file)
    print("  [DEM] 正在读取纬度数组...")
    _dem_lat_1d = np.load(lat_file)
    
    print(f"  [DEM] [OK] DEM数据加载成功:")
    print(f"         - 数据形状: {_dem_data.shape}")
    print(f"         - 经度范围: [{_dem_lon_1d.min():.2f}°, {_dem_lon_1d.max():.2f}°]")
    print(f"         - 纬度范围: [{_dem_lat_1d.min():.2f}°, {_dem_lat_1d.max():.2f}°]")
    print(f"         - 高程范围: [{_dem_data.min():.1f}m, {_dem_data.max():.1f}m]")
    
    return _dem_data, _dem_lon_1d, _dem_lat_1d


def extract_dem_window(lon, lat, window_size=3):
    """
    从DEM数据中提取指定站点位置的窗口
    
    Args:
        lon: 站点经度
        lat: 站点纬度
        window_size: 窗口大小（默认3x3）
    
    Returns:
        np.array: DEM窗口数据，形状为 (window_size, window_size)
    """
    global _dem_data, _dem_lon_1d, _dem_lat_1d
    
    if _dem_data is None:
        load_dem_data()
    
    lon_idx = np.argmin(np.abs(_dem_lon_1d - lon))
    lat_idx = np.argmin(np.abs(_dem_lat_1d - lat))
    
    half_size = window_size // 2
    lon_start = max(0, lon_idx - half_size)
    lon_end = min(_dem_data.shape[1], lon_idx + half_size + 1)
    lat_start = max(0, lat_idx - half_size)
    lat_end = min(_dem_data.shape[0], lat_idx + half_size + 1)
    
    dem_window = _dem_data[lat_start:lat_end, lon_start:lon_end]
    
    if dem_window.shape != (window_size, window_size):
        target_window = np.full((window_size, window_size), np.nan, dtype=_dem_data.dtype)
        target_lat_start = half_size - (lat_idx - lat_start)
        target_lat_end = target_lat_start + dem_window.shape[0]
        target_lon_start = half_size - (lon_idx - lon_start)
        target_lon_end = target_lon_start + dem_window.shape[1]
        target_window[target_lat_start:target_lat_end, target_lon_start:target_lon_end] = dem_window
        dem_window = target_window
    
    return dem_window


def extract_satellite_window(sat_data, lon, lat, window_size):
    """
    从卫星数据中提取指定尺寸的窗口
    
    Args:
        sat_data: 卫星数据列表，每个元素是一个通道的2D数组
        lon: 站点经度
        lat: 站点纬度
        window_size: 窗口大小（9, 15, 或 21）
    
    Returns:
        提取的窗口数据，形状为 [14, window_size, window_size]
    """
    if sat_data is None or len(sat_data) == 0:
        return np.zeros((14, window_size, window_size), dtype=np.float32)
    
    offset_map = {9: 0.16, 15: 0.28, 21: 0.40}
    if window_size not in offset_map:
        raise ValueError(f"不支持的窗口大小: {window_size}，仅支持 9, 15, 或 21")
    offset = offset_map[window_size]
    
    lons = np.linspace(lon - offset, lon + offset, window_size)
    lats = np.linspace(lat - offset, lat + offset, window_size)
    
    lonlat_indices = [utils.lonlat2xy(lon_val, lat_val) for lat_val in lats for lon_val in lons]
    
    sat_window = np.zeros((14, window_size, window_size), dtype=np.float32)
    
    for i, (x, y) in enumerate(lonlat_indices):
        row = i // window_size
        col = i % window_size
        for ch in range(min(14, len(sat_data))):
            if 0 <= x < sat_data[ch].shape[0] and 0 <= y < sat_data[ch].shape[1]:
                sat_window[ch, row, col] = sat_data[ch][x, y]
            else:
                sat_window[ch, row, col] = np.nan
    
    return sat_window


def load_satellite_data_for_time(satellite_file, use_cache=True, time_str=None):
    """
    加载指定时刻的卫星数据（带LRU缓存机制，限制内存占用）
    
    Args:
        satellite_file: 卫星文件路径
        use_cache: 是否使用缓存，默认True
        time_str: 时刻字符串（用于打印），例如 "2021060109"
    
    Returns:
        14个通道的亮温数据列表
    """
    global _satellite_cache, _max_cache_size
    
    if satellite_file is None or not os.path.exists(satellite_file):
        if time_str:
            print(f"        [卫星] {time_str}: 文件不存在，跳过")
        return None
    
    if use_cache and satellite_file in _satellite_cache:
        _satellite_cache.move_to_end(satellite_file)
        if time_str:
            print(f"        [卫星] {time_str}: 从缓存获取（无需重新加载）")
        return _satellite_cache[satellite_file]
    
    if time_str:
        print(f"        [卫星] {time_str}: 正在从文件加载...")
    
    try:
        all_data = utils.FY4A_READ(satellite_file)
        tb_data = all_data[14:]
        
        if use_cache:
            if len(_satellite_cache) >= _max_cache_size:
                oldest_key = next(iter(_satellite_cache))
                del _satellite_cache[oldest_key]
            
            _satellite_cache[satellite_file] = tb_data
        
        if time_str:
            print(f"        [卫星] {time_str}: 加载完成")
        
        return tb_data
    except Exception as e:
        if time_str:
            print(f"        [卫星] {time_str}: 加载失败 - {str(e)}")
        return None


def get_satellite_cache_stats():
    """
    获取卫星数据缓存的统计信息
    
    Returns:
        dict: 缓存统计信息
    """
    global _satellite_cache, _max_cache_size
    estimated_memory_mb = len(_satellite_cache) * 400
    return {
        'cached_files': len(_satellite_cache),
        'max_cache_size': _max_cache_size,
        'estimated_memory_mb': estimated_memory_mb,
        'estimated_memory_gb': estimated_memory_mb / 1024,
        'cache_keys': list(_satellite_cache.keys())[:10]
    }


def preload_satellite_data_for_times(times):
    """
    批量预加载多个时刻的卫星数据
    
    Args:
        times: 时间列表，每个元素是datetime对象
    
    Returns:
        dict: {时间字符串: 卫星数据} 的字典
    """
    print(f"  [卫星] 开始预加载 {len(times)} 个时刻的卫星数据...")
    loaded_count = 0
    failed_count = 0
    
    if USE_TQDM:
        if is_in_screen_or_tmux():
            progress_bar = tqdm(times, desc="  预加载卫星数据", unit="时刻", ascii=True, ncols=80)
        else:
            progress_bar = tqdm(times, desc="  预加载卫星数据", unit="时刻")
    else:
        progress_bar = simple_progress(times, desc="  预加载卫星数据", total=len(times), unit="时刻")
    
    for time in progress_bar:
        satellite_file = get_satellite_file(time)
        if satellite_file is None:
            failed_count += 1
            continue
        
        data = load_satellite_data_for_time(satellite_file, use_cache=True)
        if data is not None:
            loaded_count += 1
    
    print(f"  [卫星] [OK] 预加载完成: 成功 {loaded_count} 个，失败 {failed_count} 个")
    return loaded_count, failed_count


def get_satellite_file(time, satellite_base_dir=None):
    """
    获取指定时刻的卫星文件路径
    
    Args:
        time: datetime对象，表示时刻
        satellite_base_dir: 卫星数据根目录，如果为None则从环境变量SATELLITE_DATA_DIR获取
                           路径格式: {satellite_base_dir}/FY4A/AGRI/L1/YYYY/YYYYMMDD/
                           文件名格式: Z_SATE_C_BAWX_*_P_FY4A-_AGRI--_N_DISK_1047E_L1-_FDI-_MULT_NOM_YYYYMMDDHHMMSS_*_4000M_V0001.HDF
    
    Returns:
        卫星文件路径，如果不存在则返回None
    """
    time_utc = time - timedelta(hours=8)
    
    if satellite_base_dir is None:
        satellite_base_dir = os.environ.get('SATELLITE_DATA_DIR', '')
        if not satellite_base_dir:
            return None
    
    pattern = os.path.join(
        satellite_base_dir,
        'FY4A', 'AGRI', 'L1',
        time_utc.strftime('%Y'),
        time_utc.strftime('%Y%m%d'),
        f"Z_SATE_C_BAWX_*_P_FY4A-_AGRI--_N_DISK_1047E_L1-_FDI-_MULT_NOM_{time_utc.strftime('%Y%m%d%H%M%S')}_*_4000M_V0001.HDF"
    )
    files = glob(pattern)
    if files:
        return files[0]
    else:
        return None


def process_and_split_npy(input_dir, save_dir, date_range=None, hour_range=None):
    """
    处理所有JSON文件并按时刻保存
    
    Args:
        input_dir: 输入目录（包含按年月日组织的子目录，格式为YYYY/MM/DD/YYYYMMDDHHMMSS.json）
        save_dir: 保存目录（按时刻保存，不分割训练/验证集）
        date_range: 日期范围，格式为(start_date, end_date)，例如("20210101", "20211231")
                    如果为None，则处理所有日期
        hour_range: 时刻范围，格式为(start_hour, end_hour)，例如(9, 18)表示9点到18点（包含）
                    如果为None，则处理所有时刻
    """
    print("=" * 70)
    print("开始处理数据集")
    print("=" * 70)
    
    print("\n[步骤1/4] 加载DEM数据")
    print("-" * 70)
    try:
        load_dem_data()
        print("  [OK] DEM数据已就绪，可用于所有站点的处理")
    except Exception as e:
        print(f"  [X] DEM数据加载失败: {str(e)}")
        print("  警告: 将使用全零数组作为DEM数据占位符")
    
    print("\n[步骤2/4] 生成处理时刻列表")
    print("-" * 70)
    print(f"  输入目录: {input_dir}")
    
    if not os.path.exists(input_dir):
        print(f"  [X] 错误: 输入目录不存在: {input_dir}")
        return
    print(f"  [OK] 输入目录存在")
    
    target_times = []
    if date_range is None:
        print("  [X] 错误: 必须指定日期范围")
        return
    
    start_date, end_date = date_range
    if isinstance(start_date, str):
        start_date = datetime.strptime(start_date, "%Y%m%d")
    if isinstance(end_date, str):
        end_date = datetime.strptime(end_date, "%Y%m%d")
    
    print(f"  解析日期范围: {date_range[0]} 到 {date_range[1]}")
    
    current_date = start_date
    days_count = 0
    while current_date <= end_date:
        start_hour = hour_range[0] if hour_range else 0
        end_hour = hour_range[1] if hour_range else 23
        
        for hour in range(start_hour, end_hour + 1):
            dt = current_date.replace(hour=hour, minute=0, second=0, microsecond=0)
            target_times.append(dt)
        
        current_date += timedelta(days=1)
        days_count += 1
    
    print(f"  [OK] 共需要处理 {len(target_times)} 个时刻")
    print(f"    - 日期范围: {date_range[0]} 到 {date_range[1]} (共 {days_count} 天)")
    if hour_range:
        print(f"    - 时刻范围: {hour_range[0]} 点到 {hour_range[1]} 点 (共 {end_hour - start_hour + 1} 个小时)")
    else:
        print(f"    - 时刻范围: 0 点到 23 点 (全天24小时)")
    if len(target_times) > 0:
        print(f"    - 第一个时刻: {target_times[0].strftime('%Y%m%d%H')}")
        print(f"    - 最后一个时刻: {target_times[-1].strftime('%Y%m%d%H')}")
    
    print("\n[步骤3/4] 按时刻处理数据")
    print("-" * 70)
    print(f"  保存目录: {save_dir}")
    print(f"  [卫星] 使用LRU缓存，最多缓存 {_max_cache_size} 个时刻（约{_max_cache_size * 400 / 1024:.1f}GB）")
    print(f"  [DEM] DEM数据已全局加载，所有站点共享")
    
    print(f"  正在创建保存目录: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    print(f"  [OK] 保存目录已创建")
    
    total_samples = 0
    processed_times = 0
    skipped_times = 0
    skipped_existing = 0
    
    for idx, dt in enumerate(target_times):
        if idx > 0:
            print("\n" + "-" * 70)
        
        time_key = dt.strftime("%Y%m%d%H")
        print(f"\n  [时刻 {time_key}] 开始处理...")
        print(f"    进度: {idx + 1}/{len(target_times)}")
        
        time_file = os.path.join(save_dir, f"{time_key}.npy")
        if os.path.exists(time_file):
            file_size_mb = os.path.getsize(time_file) / (1024 * 1024)
            print(f"    [!] 文件已存在: {time_file}")
            print(f"      文件大小: {file_size_mb:.2f} MB")
            print(f"    [OK] 跳过该时刻（避免重复处理）")
            skipped_times += 1
            skipped_existing += 1
            continue
        
        json_file = os.path.join(
            input_dir,
            dt.strftime('%Y'),
            dt.strftime('%m'),
            dt.strftime('%d'),
            f"{dt.strftime('%Y%m%d%H')}0000.json"
        )
        print(f"    [自动站] JSON文件路径: {json_file}")
        
        if not os.path.exists(json_file):
            print(f"    [!] 自动站文件不存在，跳过该时刻")
            skipped_times += 1
            continue
        
        print(f"    [自动站] 正在读取JSON文件...")
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            print(f"    [OK] JSON文件读取成功")
        except Exception as e:
            print(f"    [X] 读取JSON文件失败: {str(e)}")
            skipped_times += 1
            continue
        
        station_ids = list(json_data.keys())
        print(f"    [OK] 找到 {len(station_ids)} 个站点")
        if len(station_ids) == 0:
            print(f"    [!] 该时刻没有站点数据，跳过")
            skipped_times += 1
            continue
        
        print(f"    [卫星] 正在加载卫星数据（需要2个时刻: t0, t1）...")
        t1_time = dt
        t0_time = dt - timedelta(hours=1)
        
        print(f"      - t0时刻: {t0_time.strftime('%Y%m%d%H')} (前一个时刻)")
        print(f"      - t1时刻: {t1_time.strftime('%Y%m%d%H')} (当前时刻)")
        
        t1_file = get_satellite_file(t1_time)
        t0_file = get_satellite_file(t0_time)
        
        if t1_file is None:
            print(f"    [X] t1时刻卫星文件缺失，跳过该时刻")
            skipped_times += 1
            continue
        if t0_file is None:
            print(f"    [X] t0时刻卫星文件缺失，跳过该时刻")
            skipped_times += 1
            continue
        
        print(f"      - t1文件: {os.path.basename(t1_file)}")
        print(f"      - t0文件: {os.path.basename(t0_file)}")
        
        t1_str = t1_time.strftime("%Y%m%d%H")
        t0_str = t0_time.strftime("%Y%m%d%H")
        
        t1_data = load_satellite_data_for_time(t1_file, time_str=f"t1={t1_str}")
        t0_data = load_satellite_data_for_time(t0_file, time_str=f"t0={t0_str}")
        
        if t1_data is None or t0_data is None:
            print(f"    [X] 卫星数据加载失败，跳过该时刻")
            skipped_times += 1
            continue
        
        print(f"    [OK] 卫星数据加载完成（2个时刻的数据已就绪）")
        
        print(f"    [站点] 开始处理 {len(station_ids)} 个站点...")
        time_samples = {}
        skipped_stations = 0
        
        if USE_TQDM:
            if is_in_screen_or_tmux():
                progress_bar = tqdm(station_ids, desc=f"      处理站点", leave=False, unit="站点", 
                                  ascii=True, ncols=80, mininterval=0.5)
            else:
                progress_bar = tqdm(station_ids, desc=f"      处理站点", leave=False, unit="站点")
        else:
            progress_bar = simple_progress(station_ids, desc=f"      处理站点", total=len(station_ids), unit="站点")
        
        for station_id in progress_bar:
            station_data = json_data[station_id]
            
            try:
                lat = float(station_data.get('Lat', 0))
                lon = float(station_data.get('Lon', 0))
                if lat == 0 or lon == 0:
                    skipped_stations += 1
                    continue
                
                altitude = station_data.get('Alti', '0')
                try:
                    altitude = float(altitude)
                    if altitude < 0:
                        altitude = 0.0
                except:
                    altitude = 0.0
                
                precipitation = station_data.get('PRE_1h', '999999')
                try:
                    precipitation = float(precipitation)
                    if precipitation == 999999 or precipitation < 0:
                        precipitation = 0.0
                except:
                    precipitation = 0.0
                
                month = dt.month
                hour = dt.hour
                
                sat_t0_s9 = extract_satellite_window(t0_data, lon, lat, 9)
                sat_t0_s15 = extract_satellite_window(t0_data, lon, lat, 15)
                sat_t0_s21 = extract_satellite_window(t0_data, lon, lat, 21)
                
                sat_t1_s9 = extract_satellite_window(t1_data, lon, lat, 9)
                sat_t1_s15 = extract_satellite_window(t1_data, lon, lat, 15)
                sat_t1_s21 = extract_satellite_window(t1_data, lon, lat, 21)
                
                try:
                    dem_s9 = extract_dem_window(lon, lat, window_size=9)
                    dem_s9 = dem_s9[None, :, :].astype(np.float32)
                    
                    dem_s15 = extract_dem_window(lon, lat, window_size=15)
                    dem_s15 = dem_s15[None, :, :].astype(np.float32)
                    
                    dem_s21 = extract_dem_window(lon, lat, window_size=21)
                    dem_s21 = dem_s21[None, :, :].astype(np.float32)
                except Exception as e:
                    dem_s9 = np.zeros((1, 9, 9), dtype=np.float32)
                    dem_s15 = np.zeros((1, 15, 15), dtype=np.float32)
                    dem_s21 = np.zeros((1, 21, 21), dtype=np.float32)
                
                sample = {
                    "time_key": time_key,
                    "datetime_str": time_key,
                    "station_id": station_id,
                    "lon": np.array(lon, dtype=np.float32),
                    "lat": np.array(lat, dtype=np.float32),
                    "altitude": np.array(altitude, dtype=np.float32),
                    "month": np.array(month, dtype=np.int64),
                    "hour": np.array(hour, dtype=np.int64),
                    "sat_t0_s9": sat_t0_s9.astype(np.float32),
                    "sat_t0_s15": sat_t0_s15.astype(np.float32),
                    "sat_t0_s21": sat_t0_s21.astype(np.float32),
                    "sat_t1_s9": sat_t1_s9.astype(np.float32),
                    "sat_t1_s15": sat_t1_s15.astype(np.float32),
                    "sat_t1_s21": sat_t1_s21.astype(np.float32),
                    "dem_s9": dem_s9.astype(np.float32),
                    "dem_s15": dem_s15.astype(np.float32),
                    "dem_s21": dem_s21.astype(np.float32),
                    "pre_1h": np.array(precipitation, dtype=np.float32),
                }
                
                time_samples[station_id] = sample
                
            except Exception as e:
                skipped_stations += 1
                continue
        
        print(f"    [OK] 站点处理完成")
        print(f"      - 有效站点: {len(time_samples)} 个")
        if skipped_stations > 0:
            print(f"      - 跳过站点: {skipped_stations} 个（经纬度无效或处理失败）")
        
        if len(time_samples) > 0:
            print(f"    [保存] 正在保存该时刻的数据...")
            time_file = os.path.join(save_dir, f"{time_key}.npy")
            print(f"      文件路径: {time_file}")
            np.save(time_file, time_samples)
            
            if os.path.exists(time_file):
                file_size_mb = os.path.getsize(time_file) / (1024 * 1024)
                print(f"      [OK] 保存成功: {len(time_samples)} 个样本，文件大小 {file_size_mb:.2f} MB")
            else:
                print(f"      [X] 保存失败: 文件不存在")
            
            total_samples += len(time_samples)
            processed_times += 1
            print(f"    [OK] 时刻 {time_key} 处理完成")
        else:
            print(f"    [!] 该时刻没有有效样本，跳过保存")
            skipped_times += 1
    
    print("\n[步骤4/4] 处理完成")
    print("=" * 70)
    print("处理统计:")
    print(f"  - 总时刻数: {len(target_times)}")
    print(f"  - 成功处理: {processed_times} 个时刻")
    print(f"  - 跳过时刻: {skipped_times} 个时刻")
    if skipped_existing > 0:
        print(f"    * 文件已存在（跳过）: {skipped_existing} 个时刻")
        print(f"    * 其他原因（文件缺失或数据无效）: {skipped_times - skipped_existing} 个时刻")
    print(f"  - 总样本数: {total_samples} 个")
    if processed_times > 0:
        avg_samples = total_samples / processed_times
        print(f"  - 平均每时刻: {avg_samples:.1f} 个样本")
    print(f"\n保存路径: {save_dir}")
    print(f"  - 文件格式: 每个时刻一个npy文件，文件名格式为 YYYYMMDDHH.npy")
    print(f"  - 文件内容: 字典格式，key为station_id，value为样本数据")
    print(f"  - 样本结构: 包含站点信息、卫星数据（2时刻×3尺寸）、DEM数据、降水量标签")
    print("=" * 70)


if __name__ == "__main__":
    input_dir = os.environ.get('STATION_DATA_DIR', '')
    save_dir = os.environ.get('DATASET_SAVE_DIR', '')
    
    if not input_dir:
        raise ValueError("请设置环境变量STATION_DATA_DIR，指向自动站数据根目录（格式：YYYY/MM/DD/YYYYMMDDHHMMSS.json）")
    if not save_dir:
        raise ValueError("请设置环境变量DATASET_SAVE_DIR，指向数据集保存目录")
    
    date_range = ("20210101", "20211231")
    hour_range = None
    
    process_and_split_npy(input_dir, save_dir, 
                         date_range=date_range, 
                         hour_range=hour_range)
