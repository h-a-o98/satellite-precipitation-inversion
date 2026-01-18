import math
import h5py
import torch
import random
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from global_land_mask import globe
from datetime import datetime, timedelta
from sklearn.metrics import confusion_matrix


# 读取FY4A的数据,返回所有通道的辐射定标后的数据和亮温值
def FY4A_READ(filename):
    AGRI = h5py.File(filename, 'r')
    NOM01 = AGRI.get('NOMChannel01')
    NOM02 = AGRI.get('NOMChannel02')
    NOM03 = AGRI.get('NOMChannel03')
    NOM04 = AGRI.get('NOMChannel04')
    NOM05 = AGRI.get('NOMChannel05')
    NOM06 = AGRI.get('NOMChannel06')
    NOM07 = AGRI.get('NOMChannel07')
    NOM08 = AGRI.get('NOMChannel08')
    NOM09 = AGRI.get('NOMChannel09')
    NOM10 = AGRI.get('NOMChannel10')
    NOM11 = AGRI.get('NOMChannel11')
    NOM12 = AGRI.get('NOMChannel12')
    NOM13 = AGRI.get('NOMChannel13')
    NOM14 = AGRI.get('NOMChannel14')
    # 辐射定标：REF=CAL_Scale*DN+CAL_Offset
    N01 = np.array(NOM01)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[0]
    ref01 = CALIBRATION1[0] * N01 + CALIBRATION1[1]
    B1 = np.where(ref01 > 0, ref01, 0)
    N02 = np.array(NOM02)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[1]
    ref02 = CALIBRATION1[0] * N02 + CALIBRATION1[1]
    B2 = np.where(ref02 > 0, ref02, 0)
    N03 = np.array(NOM03)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[2]
    ref03 = CALIBRATION1[0] * N03 + CALIBRATION1[1]
    B3 = np.where(ref03 > 0, ref03, 0)
    N04 = np.array(NOM04)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[3]
    ref04 = CALIBRATION1[0] * N04 + CALIBRATION1[1]
    B4 = np.where(ref04 > 0, ref04, 0)
    N05 = np.array(NOM05)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[4]
    ref05 = CALIBRATION1[0] * N05 + CALIBRATION1[1]
    B5 = np.where(ref05 > 0, ref05, 0)
    N06 = np.array(NOM06)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[5]
    ref06 = CALIBRATION1[0] * N06 + CALIBRATION1[1]
    B6 = np.where(ref06 > 0, ref06, 0)
    N07 = np.array(NOM07)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[6]
    ref07 = CALIBRATION1[0] * N07 + CALIBRATION1[1]
    B7 = np.where(ref07 > 0, ref07, 0)
    N08 = np.array(NOM08)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[7]
    ref08 = CALIBRATION1[0] * N08 + CALIBRATION1[1]
    B8 = np.where(ref08 > 0, ref08, 0)
    N09 = np.array(NOM09)
    CALIBRATION1 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[8]
    ref09 = CALIBRATION1[0] * N09 + CALIBRATION1[1]
    B9 = np.where(ref09 > 0, ref09, 0)
    N10 = np.array(NOM10)
    CALIBRATION2 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[9]
    ref10 = CALIBRATION2[0] * N10 + CALIBRATION2[1]
    B10 = np.where(ref10 > 0, ref10, 0)
    N11 = np.array(NOM11)
    CALIBRATION3 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[10]
    ref11 = CALIBRATION3[0] * N11 + CALIBRATION3[1]
    B11 = np.where(ref11 > 0, ref11, 0)
    N12 = np.array(NOM12)
    CALIBRATION4 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[11]
    ref12 = CALIBRATION4[0] * N12 + CALIBRATION4[1]
    B12 = np.where(ref12 > 0, ref12, 0)
    N13 = np.array(NOM13)
    CALIBRATION5 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[12]
    ref13 = CALIBRATION5[0] * N13 + CALIBRATION5[1]
    B13 = np.where(ref13 > 0, ref13, 0)
    N14 = np.array(NOM14)
    CALIBRATION6 = AGRI.get('CALIBRATION_COEF(SCALE+OFFSET)')[13]
    ref14 = CALIBRATION6[0] * N14 + CALIBRATION6[1]
    B14 = np.where(ref14 > 0, ref14, 0)

    def planckInvert(wavel, Llambda):
        c = 2.99792458e+08
        h = 6.62606876e-34
        kb = 1.3806503e-23
        c1 = 2. * h * c ** 2.
        c2 = h * c / kb

        Llambda_1 = Llambda * 1.e6
        wavel = wavel * 1.e-6
        Tbright = (c2 / (wavel * np.log(c1 / (wavel ** 5. * Llambda_1) + 1.)))

        return Tbright
    TB1 = planckInvert(0.47, B1)
    TB2 = planckInvert(0.65, B2)
    TB3 = planckInvert(0.83, B3)
    TB4 = planckInvert(1.37, B4)
    TB5 = planckInvert(1.61, B5)
    TB6 = planckInvert(2.22, B6)
    TB7 = planckInvert(3.72, B7)
    TB8 = planckInvert(3.72, B8)
    TB9 = planckInvert(6.25, B9)
    TB10 = planckInvert(7.10, B10)
    TB11 = planckInvert(8.50, B11)
    TB12 = planckInvert(10.8, B12)
    TB13 = planckInvert(12.5, B13)
    TB14 = planckInvert(13.5, B14)
    return B1,B2,B3,B4,B5,B6,B7,B8,B9,B10,B11,B12,B13,B14,TB1, TB2, TB3, TB4, TB5, TB6, TB7, TB8, TB9, TB10, TB11, TB12, TB13, TB14


# 读取FY4B的数据,返回所有通道的辐射定标后的数据和亮温值
def FY4B_READ(filename):
    """
    返回FY4B所有通道的辐射定标后的数据和亮温值
    """
    with h5py.File(filename, 'r') as AGRI:
        NOM01 = AGRI['Data/NOMChannel01'][:]
        NOM02 = AGRI['Data/NOMChannel02'][:]
        NOM03 = AGRI['Data/NOMChannel03'][:]
        NOM04 = AGRI['Data/NOMChannel04'][:]
        NOM05 = AGRI['Data/NOMChannel05'][:]
        NOM06 = AGRI['Data/NOMChannel06'][:]
        NOM07 = AGRI['Data/NOMChannel07'][:]
        NOM08 = AGRI['Data/NOMChannel08'][:]
        NOM09 = AGRI['Data/NOMChannel09'][:]
        NOM10 = AGRI['Data/NOMChannel10'][:]
        NOM11 = AGRI['Data/NOMChannel11'][:]
        NOM12 = AGRI['Data/NOMChannel12'][:]
        NOM13 = AGRI['Data/NOMChannel13'][:]
        NOM14 = AGRI['Data/NOMChannel14'][:]
        NOM15 = AGRI['Data/NOMChannel15'][:]
        CALIBRATION = AGRI['Calibration/CALIBRATION_COEF(SCALE+OFFSET)'][:]
        # 辐射定标：REF=CAL_Scale*DN+CAL_Offset
        ref01 = CALIBRATION[0][0] * NOM01 + CALIBRATION[0][1]
        B1 = np.where(ref01 > 0, ref01, 0)
        ref02 = CALIBRATION[1][0] * NOM02 + CALIBRATION[1][1]
        B2 = np.where(ref02 > 0, ref02, 0)
        ref03 = CALIBRATION[2][0] * NOM03 + CALIBRATION[2][1]
        B3 = np.where(ref03 > 0, ref03, 0)
        ref04 = CALIBRATION[3][0] * NOM04 + CALIBRATION[3][1]
        B4 = np.where(ref04 > 0, ref04, 0)
        ref05 = CALIBRATION[4][0] * NOM05 + CALIBRATION[4][1]
        B5 = np.where(ref05 > 0, ref05, 0)
        ref06 = CALIBRATION[5][0] * NOM06 + CALIBRATION[5][1]
        B6 = np.where(ref06 > 0, ref06, 0)
        ref07 = CALIBRATION[6][0] * NOM07 + CALIBRATION[6][1]
        B7 = np.where(ref07 > 0, ref07, 0)
        ref08 = CALIBRATION[7][0] * NOM08 + CALIBRATION[7][1]
        B8 = np.where(ref08 > 0, ref08, 0)
        ref09 = CALIBRATION[8][0] * NOM09 + CALIBRATION[8][1]
        B9 = np.where(ref09 > 0, ref09, 0)
        ref10 = CALIBRATION[9][0] * NOM10 + CALIBRATION[9][1]
        B10 = np.where(ref10 > 0, ref10, 0)
        ref11 = CALIBRATION[10][0] * NOM11 + CALIBRATION[10][1]
        B11 = np.where(ref11 > 0, ref11, 0)
        ref12 = CALIBRATION[11][0] * NOM12 + CALIBRATION[11][1]
        B12 = np.where(ref12 > 0, ref12, 0)
        ref13 = CALIBRATION[12][0] * NOM13 + CALIBRATION[12][1]
        B13 = np.where(ref13 > 0, ref13, 0)
        ref14 = CALIBRATION[13][0] * NOM14 + CALIBRATION[13][1]
        B14 = np.where(ref14 > 0, ref14, 0)
        ref15 = CALIBRATION[14][0] * NOM15 + CALIBRATION[14][1]
        B15 = np.where(ref15 > 0, ref15, 0)

        # 通过反转普朗克函数将辐射亮度转换为亮温
        def planckInvert(wavel, Llambda):
            c = 2.99792458e+08  # 光速 (m/s)
            h = 6.62606876e-34  # 普朗克常数 (J·s)
            kb = 1.3806503e-23  # 玻尔兹曼常数 (J/K)
            c1 = 2. * h * c ** 2.
            c2 = h * c / kb

            Llambda_1 = Llambda * 1.e6
            wavel = wavel * 1.e-6
            Tbright = (c2 / (wavel * np.log(c1 / (wavel ** 5. * Llambda_1) + 1.)))
            # Tbright = (h / (kb * np.log(c1 / (wavel ** 5. * Llambda) + 1.)))
            return Tbright

        TB1 = planckInvert(0.47, B1)
        TB2 = planckInvert(0.65, B2)
        TB3 = planckInvert(0.825, B3)
        TB4 = planckInvert(1.379, B4)
        TB5 = planckInvert(1.61, B5)
        TB6 = planckInvert(2.225, B6)
        TB7 = planckInvert(3.75, B7)
        TB8 = planckInvert(3.75, B8)
        TB9 = planckInvert(6.25, B9)
        TB10 = planckInvert(6.95, B10)
        TB11 = planckInvert(7.42, B11)
        TB12 = planckInvert(8.55, B12)
        TB13 = planckInvert(10.8, B13)
        TB14 = planckInvert(12.0, B14)
        TB15 = planckInvert(13.3, B15)
        return (B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12, B13, B14, B15,
                TB1, TB2, TB3, TB4, TB5, TB6, TB7, TB8, TB9, TB10, TB11, TB12, TB13, TB14, TB15)


# # 定义常量
# PI = np.pi
# EA = 6378.137  # 地球的半长轴 [km]
# EB = 6356.7523  # 地球的短半轴 [km]
# H = 42164  # 地心到卫星质心的距离 [km]
# DLON = 133.0  # 卫星星下点所在经度
#
# # 定义各类型的参数
# PARAMS = {
#     250: {
#         'COFF': 21983.5,
#         'CFAC': 163730199,
#         'LOFF': 21983.5,
#         'LFAC': 163730199,
#     },
#     500: {
#         'COFF': 10991.5,
#         'CFAC': 81865099,
#         'LOFF': 10991.5,
#         'LFAC': 81865099,
#     },
#     1000: {
#         'COFF': 5495.5,
#         'CFAC': 40932549,
#         'LOFF': 5495.5,
#         'LFAC': 40932549,
#     },
#     2000: {
#         'COFF': 2747.5,
#         'CFAC': 20466274,
#         'LOFF': 2747.5,
#         'LFAC': 20466274,
#     },
#     4000: {
#         'COFF': 1373.5,
#         'CFAC': 10233137,
#         'LOFF': 1373.5,
#         'LFAC': 10233137,
#     },
# }

# 将经纬度坐标转换为像素坐标
def lonlat2xy(lon, lat, type=4000):
    """
    将地理坐标（经纬度）转换为对应的像素坐标

    :param lon: 经度值
    :param lat: 纬度值
    :param type: 分辨率类型，默认为4000
    :param yyd: 卫星星下点所在经度
    :return: l: float, 对应的像素行号       c: float, 对应的像素列号。

    """

    h = 42164  # 地心到卫星质心的距离 [km]
    ea = 6378.137  # 地球的半长轴 [km]
    eb = 6356.7523  # 地球的短半轴 [km]
    yyd = 104.7  # 卫星星下点所在经度(21年的FY4A星下点经度为104.7度)
    # yyd = 105.0  # 卫星星下点所在经度(24年的FY4B星下点经度为105.0度)

    if type == 250:
        COFF = 21983.5
        CFAC = 163730199
        LOFF = 21983.5
        LFAC = 163730199
    elif type == 500:
        COFF = 10991.5
        CFAC = 81865099
        LOFF = 10991.5
        LFAC = 81864099
    elif type == 1000:
        COFF = 5495.5
        CFAC = 40932549
        LOFF = 5495.5
        LFAC = 40932549
    elif type == 2000:
        COFF = 2747.5
        CFAC = 20466274
        LOFF = 2747.5
        LFAC = 20466274
    elif type == 4000:
        COFF = 1373.5
        CFAC = 10233137
        LOFF = 1373.5
        LFAC = 10233137
    else:
        COFF = 1373.5
        CFAC = 10233137
        LOFF = 1373.5
        LFAC = 10233137

    lon = lon * np.pi / 180
    lat = lat * np.pi / 180
    yye = lon
    ppe = np.arctan((np.power(eb, 2) / np.power(ea, 2)) * np.tan(lat))
    re = eb / np.sqrt(1 - ((np.power(ea, 2) - np.power(eb, 2)) / np.power(ea, 2) * np.power(np.cos(ppe), 2)))
    r1 = h - re * np.cos(ppe) * np.cos(yye - yyd * np.pi / 180)
    r2 = -re * np.cos(ppe) * np.sin(yye - yyd * np.pi / 180)
    r3 = re * np.sin(ppe)
    rn = np.sqrt(r1 * r1 + r2 * r2 + r3 * r3)
    x = np.arctan(-(r2 / r1))
    y = np.arcsin(-(r3 / rn))
    c = COFF + x * 180 / np.pi * math.pow(2, -16) * CFAC
    l = LOFF + y * 180 / np.pi * math.pow(2, -16) * LFAC
    return int(l), int(c)


# 将像素坐标转换为地理坐标（经纬度）
def xy2lonlat(l, c, type=4000):
    """
    将像素坐标转换为地理坐标（经纬度）

    :param l: 像素行号
    :param c: 像素列号
    :param type: 分辨率类型，默认为4000
    :param yyd: 卫星星下点所在经度
    :return:lon: float, 对应的经度值       lat: float, 对应的纬度值
    """

    h = 42164  # 地心到卫星质心的距离 [km]
    ea = 6378.137  # 地球的半长轴 [km]
    eb = 6356.7523  # 地球的短半轴 [km]
    yyd = 104.7  # 卫星星下点所在经度(21年的FY4A星下点经度为104.7度)
    # yyd = 105.0  # 卫星星下点所在经度(24年的FY4B星下点经度为105.0度)

    if type == 250:
        COFF = 21983.5
        CFAC = 163730199
        LOFF = 21983.5
        LFAC = 163730199
    elif type == 500:
        COFF = 10991.5
        CFAC = 81865099
        LOFF = 10991.5
        LFAC = 81864099
    elif type == 1000:
        COFF = 5495.5
        CFAC = 40932549
        LOFF = 5495.5
        LFAC = 40932549
    elif type == 2000:
        COFF = 2747.5
        CFAC = 20466274
        LOFF = 2747.5
        LFAC = 20466274
    elif type == 4000:
        COFF = 1373.5
        CFAC = 10233137
        LOFF = 1373.5
        LFAC = 10233137
    else:
        COFF = 1373.5
        CFAC = 10233137
        LOFF = 1373.5
        LFAC = 10233137
    x = math.pi * (c - COFF) / (180 * math.pow(2, -16) * CFAC)
    y = math.pi * (l - LOFF) / (180 * math.pow(2, -16) * LFAC)
    sd1 = np.power(h * np.cos(x) * np.cos(y), 2) - (
            np.power(np.cos(y), 2) + np.power(ea, 2) / np.power(eb, 2) * np.power(np.sin(y), 2)) * (
                  np.power(h, 2) - np.power(ea, 2))
    sd2 = np.where(sd1 >= 0, sd1, 0)
    sd = np.sqrt(sd2)
    sn = (h * np.cos(x) * np.cos(y) - sd) / (
            np.power(np.cos(y), 2) + np.power(ea, 2) / np.power(eb, 2) * np.power(np.sin(y), 2))
    s1 = h - sn * np.cos(x) * np.cos(y)
    s2 = sn * np.sin(x) * np.cos(y)
    s3 = -sn * np.sin(y)
    sxy = np.sqrt(np.power(s1, 2) + np.power(s2, 2))
    # lon = 180 / np.pi * np.arctan(s2 / s1) + 104.7
    lon = 180 / np.pi * np.arctan(s2 / s1) + yyd
    lat = 180 / np.pi * np.arctan(np.power(ea, 2) / np.power(eb, 2) * s3 / sxy)
    lon = np.where(sd1 >= 0, lon, np.nan)
    lat = np.where(sd1 >= 0, lat, np.nan)
    return lon, lat


# 返回指定经纬度范围内的数据
def extract_data_in_range(data, lon_min, lon_max, lat_min, lat_max):
    """
    提取指定经纬度范围内的数据。
    :param data:  数据
    :param lon_min:  经度最小值
    :param lon_max:  经度最大值
    :param lat_min:  纬度最小值
    :param lat_max:  纬度最大值
    :return:  提取后的数据
    """
    # 计算经纬度范围内的像素数量
    nx = int(np.round((lon_max - lon_min) / 0.04, 0)) + 1  # nx的shape是(1,)
    ny = int(np.round((lat_max - lat_min) / 0.04, 0)) + 1
    lonss = np.array([round(lon_min + 0.04 * i, 2) for i in range(nx)])  # lonss的shape是(1,nx)
    latss = np.array([round(lat_max - 0.04 * i, 2) for i in range(ny)])

    # 将经纬度坐标转换为像素坐标
    olon, olat = np.meshgrid(lonss, latss)
    olons = np.reshape(olon, (ny * nx))  # olons的shape是(nx*ny,)
    olats = np.reshape(olat, (ny * nx))
    l, c = lonlat2xy(olons, olats, type=4000)
    ls = np.reshape(l, (ny, nx))  # ls的shape是(ny,nx)
    cs = np.reshape(c, (ny, nx))

    # index_x = np.round(ls - move)
    # index_x = np.round(ls - 1)
    # index_y = np.round(cs - 5)
    index_x = np.round(ls)
    index_y = np.round(cs)
    lz_0 = index_x < 0
    lz_max = index_x > 2748
    cz_0 = index_y < 0
    cz_max = index_y > 2748
    mask = lz_0 + lz_max + cz_0 + cz_max
    index_x = np.array(index_x, dtype='int')
    index_y = np.array(index_y, dtype='int')
    index_x[mask] = 0
    index_y[mask] = 0

    # 提取指定范围内的数据
    selected_data = data[index_x, index_y]
    return selected_data


# 返回指定经纬度范围内的数据，并将陆地数据掩盖
def extract_data_in_range_with_masked(data, lon_min, lon_max, lat_min, lat_max):
    nx = int(np.round((lon_max - lon_min) / 0.04, 0)) + 1  # nx的shape是(1,)
    ny = int(np.round((lat_max - lat_min) / 0.04, 0)) + 1
    lonss = np.array([round(lon_min + 0.04 * i, 2) for i in range(nx)])  # lonss的shape是(1,nx)
    latss = np.array([round(lat_max - 0.04 * i, 2) for i in range(ny)])

    # 将经纬度坐标转换为像素坐标
    olon, olat = np.meshgrid(lonss, latss)
    olons = np.reshape(olon, (ny * nx))  # olons的shape是(nx*ny,)
    olats = np.reshape(olat, (ny * nx))
    l, c = lonlat2xy(olons, olats, type=4000)
    ls = np.reshape(l, (ny, nx))  # ls的shape是(ny,nx)
    cs = np.reshape(c, (ny, nx))

    # index_x = np.round(ls - move)
    index_x = np.round(ls - 1)
    index_y = np.round(cs - 5)
    lz_0 = index_x < 0
    lz_max = index_x > 2748
    cz_0 = index_y < 0
    cz_max = index_y > 2748
    mask = lz_0 + lz_max + cz_0 + cz_max
    index_x = np.array(index_x, dtype='int')
    index_y = np.array(index_y, dtype='int')
    index_x[mask] = 0
    index_y[mask] = 0

    selected_data = data[index_x, index_y]

    # 使用global-land-mask检查并掩盖陆地数据
    if HAS_GLOBAL_LAND_MASK:
        for i in range(ny):
            for j in range(nx):
                if globe.is_land(latss[i], lonss[j]):
                    selected_data = selected_data.astype(float)
                    selected_data[i, j] = np.nan
    else:
        # 如果没有安装global_land_mask，发出警告但不影响功能
        import warnings
        warnings.warn("global_land_mask未安装，extract_data_in_range_with_masked函数无法掩盖陆地数据")

    return selected_data


# 中国标准时间CST 转换为 协调世界时间UTC
def CST_to_UTC(cst_datetime):
    """
    将中国标准时间CST 转换为 协调世界时间UTC
    :param cst_datetime: CST时间字符串
    :return: UTC时间字符串
    """
    local_dt = datetime.strptime(cst_datetime, '%Y%m%d%H%M%S')
    utc_dt = local_dt - timedelta(hours=8)
    utc_date_str = utc_dt.strftime('%Y%m%d')
    utc_time_str = utc_dt.strftime('%H%M%S')
    return utc_date_str, utc_time_str


# 协调世界时间UTC 转换为 中国标准时间CST
def UTC_to_CST(utc_datetime):
    """
    将协调世界时间UTC 转换为 中国标准时间CST
    :param utc_datetime: UTC时间字符串
    :return: CST时间字符串
    """
    utc_dt = datetime.strptime(utc_datetime, '%Y%m%d%H%M%S')
    local_dt = utc_dt + timedelta(hours=8)
    local_date_str = local_dt.strftime('%Y%m%d')
    local_time_str = local_dt.strftime('%H%M%S')
    return local_date_str, local_time_str


def plot_final_losses(train_losses, val_losses, save_path=None, figsize=(10, 6)):
    """
    训练曲线可视化函数

    参数：
    train_losses (list) - 训练损失列表
    val_losses (list) - 验证损失列表
    save_path (str) - 图片保存路径（可选）
    figsize (tuple) - 图片尺寸，默认(10,6)
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib或seaborn未安装，无法使用plot_final_losses函数。请安装: pip install matplotlib seaborn")

    # 设置绘图样式
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=1.2, rc={"lines.linewidth": 2.5})
    plt.figure(figsize=figsize, dpi=100)

    # 绘制曲线
    epochs = np.arange(1, len(train_losses) + 1)
    train_line, = plt.plot(epochs, train_losses,
                           color='#1f77b4',  # 更现代的颜色
                           linestyle='-',
                           marker='o',
                           markersize=4,
                           alpha=0.8,
                           label='Training Loss')

    val_line, = plt.plot(epochs, val_losses,
                         color='#ff7f0e',
                         linestyle='--',
                         marker='s',
                         markersize=4,
                         alpha=0.8,
                         label='Validation Loss')

    # 标出最小验证损失点
    min_val_idx = np.argmin(val_losses)
    plt.scatter(epochs[min_val_idx], val_losses[min_val_idx],
                color='red',
                zorder=5,
                s=100,
                label=f'Best Val Loss: {val_losses[min_val_idx]:.4f}')

    # 样式优化
    plt.title('Training and Validation Loss\n', fontsize=14, pad=20)
    plt.xlabel('Epochs', fontsize=12, labelpad=10)
    plt.ylabel('Loss', fontsize=12, labelpad=10)

    # 横坐标智能间隔显示
    max_epochs = len(train_losses)
    if max_epochs <= 20:
        xticks = np.arange(1, max_epochs + 1)
    else:
        # 超过20个epoch时自动间隔显示
        step = max(1, int(max_epochs / 10))  # 自动计算间隔步长
        xticks = np.arange(1, max_epochs + 1, step)
        # 确保包含最后一个epoch
        if xticks[-1] != max_epochs:
            xticks = np.append(xticks, max_epochs)

    plt.xticks(xticks, fontsize=10, rotation=30)  # 适度旋转防止重叠

    # 自动调整y轴范围
    min_loss = min(min(train_losses), min(val_losses))
    max_loss = max(max(train_losses), max(val_losses))

    # 计算合理的纵轴范围（不从0开始）
    ymin = max(0, min_loss - 0.05 * (max_loss - min_loss))  # 下边界保留5%缓冲
    ymax = max_loss + 0.05 * (max_loss - min_loss)  # 上边界保留5%缓冲
    plt.ylim(ymin, ymax)

    # 网格线优化
    plt.grid(True,
             linestyle='--',
             alpha=0.3,
             which='both',
             color='grey')

    # 图例设置
    legend = plt.legend(
        handles=[train_line, val_line,
                 plt.Line2D([0], [0], marker='o', color='w',
                            markerfacecolor='red', markersize=10, label='最佳验证点')],  # 添加label参数
        labels=['Training Loss', 'Validation Loss', 'Min Val Loss'],  # 显式指定所有标签
        loc='upper right'
    )

    legend.get_frame().set_facecolor('#f5f5f5')

    # 调整布局
    plt.tight_layout()

    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"损失函数图像保存在 {save_path}")

    plt.show()


def plot_confusion_matrix(cm, font_size=12):
    """
    绘制美化版混淆矩阵

    参数：
    cm : ndarray of shape (n_classes, n_classes)
        sklearn.metrics.confusion_matrix的输出
    font_size : int, 可选
        基础字体大小，根据分类数量会自动调整
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib未安装，无法使用plot_confusion_matrix函数。请安装: pip install matplotlib")
    
    n_classes = cm.shape[0]
    fig, ax = plt.subplots(figsize=(n_classes * 1.2, n_classes))

    # 动态调整字体大小
    cell_font_size = max(8, font_size - n_classes // 3)
    label_font_size = max(10, font_size - n_classes // 5)

    # 绘制热力图
    im = ax.imshow(cm, cmap=plt.cm.Blues, aspect='auto')

    # 添加色条
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.tick_params(labelsize=cell_font_size)

    # 坐标轴设置
    ticks = np.arange(n_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(ticks, fontsize=label_font_size, rotation=45, ha='right')
    ax.set_yticklabels(ticks, fontsize=label_font_size)
    ax.set_xlabel('Predicted Label', fontsize=label_font_size + 2, labelpad=10)
    ax.set_ylabel('True Label', fontsize=label_font_size + 2, labelpad=10)

    # 自适应数值标注
    max_val = cm.max()
    for i in range(n_classes):
        for j in range(n_classes):
            color_threshold = max_val * 0.5
            text_color = 'white' if cm[i, j] > color_threshold else 'black'
            ax.text(j, i, f"{cm[i, j]:d}",
                    ha='center', va='center',
                    color=text_color,
                    fontsize=cell_font_size,
                    fontweight='bold' if cm[i, j] == max_val else None)

    # 添加网格线
    ax.set_xticks(ticks - 0.5, minor=True)
    ax.set_yticks(ticks - 0.5, minor=True)
    ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    plt.show()


def setup_seed(seed):
    """设置随机种子（需要torch）"""
    if not HAS_TORCH:
        raise ImportError("torch未安装，无法使用setup_seed函数。请安装torch或使用其他随机种子设置方法。")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




if __name__ == '__main__':
    # 绘制100个epoch的训练曲线
    # plot_final_losses(np.random.rand(100) * 0.8 + 0.2, np.random.rand(100) * 0.8 + 0.2)
    # 生成示例数据（7分类）
    if HAS_SKLEARN and HAS_MATPLOTLIB:
        y_true = [0, 1, 2, 3, 4, 5, 6] * 10
        y_pred = [0, 1, 1, 3, 4, 5, 6] * 10  # 故意制造一些错误

        cm = confusion_matrix(y_true, y_pred)
        plot_confusion_matrix(cm)
    else:
        print("需要安装sklearn和matplotlib才能运行示例代码")

