# ============================================================
# 不规则集装器分层随机切割数据生成脚本
# 针对 AKE、pmc_F_ld、pmc_md11f_md、pge_md11f_md 四种集装器
# 每种集装器各生成 10000 个训练样本，分别保存为独立 Excel 文件
# 以 10cm 为一个离散单位
# ============================================================

import numpy as np
import pandas as pd
from copy import deepcopy
import time
import os

# ============================================================
# 请确保以下模块与本脚本在同一目录下：
#   my_imports.py（包含 Item、SpaceFree 类）
#   can_place_item.py
#   place_item.py
#   save_result.py
#   get_item_order.py
# ============================================================
from my_imports import Item, SpaceFree
from can_place_item import can_place_item
from place_item import place_item
from save_result import save_result
from get_item_order import get_item_order


# ============================================================
# 集装器参数配置
# 字段说明：
#   layers       : 分层参数列表，每层包含：
#       length   : 该层长度（离散单位）
#       width    : 该层宽度（离散单位）
#       height   : 该层高度（离散单位）
#       z_offset : 该层底面在集装器全局坐标系中的z起点
#       item_min : 货物三维最小尺寸 [l_min, w_min, h_min]
#       item_max : 货物三维最大尺寸 [l_max, w_max, h_max]
#   valid_volume       : 集装器合法可用体积（所有层体积之和）
#   target_avg_items   : 目标平均每箱货物数量（用于自适应p值调节）
# ============================================================
CONTAINER_CONFIGS = {

    'AKE': {
        # 飘板型，下货舱
        # 实际尺寸：144 × 195 × 153 cm → 离散：14 × 20 × 15
        # 轮廓拐点：宽150cm在高0cm处，宽195cm在高50cm处
        # 即：高度0~50cm（离散0~5）宽度只能用到150cm（离散15）
        #     高度50~153cm（离散5~15）宽度可用195cm（离散20）
        # 下层：14 × 15 × 5（高度0~5）
        # 上层：14 × 20 × 10（高度5~15）
        'layers': [
            {
                'length':   14,
                'width':    15,
                'height':    5,
                'z_offset':  0,
                'item_min': [2, 2, 2],
                'item_max': [7, 7, 5],  # 修复：原为2，层高5不能被2整除，导致无限循环；改为5允许货物贴满层高
            },
            {
                'length':   14,
                'width':    20,
                'height':   10,
                'z_offset':  5,
                'item_min': [2, 2, 2],
                'item_max': [7, 10, 5],
            },
        ],
        'valid_volume':     14 * 15 * 5 + 14 * 20 * 10,   # = 3850
        'target_avg_items': 15,
    },

    'pmc_F_ld': {
        # 飘板型，下货舱（集装板）
        # 实际尺寸：243 × 405 × 153 cm → 离散：24 × 41 × 15
        # 轮廓拐点：两侧各有飘板
        #   拐点1：(44,0)/(0,50) → 宽度受限区域在高度0~50cm（离散0~5）
        #   拐点2：(0,50)/(361,0) → 可用宽度约为361cm（离散36）
        # 下层：24 × 36 × 5（高度0~5，去掉两侧飘板后的可用宽度）
        # 上层：24 × 41 × 10（高度5~15，全宽）
        'layers': [
            {
                'length':   24,
                'width':    36,
                'height':    5,
                'z_offset':  0,
                'item_min': [2, 2, 2],
                'item_max': [12, 18, 5],  # 修复：原为2，层高5不能被2整除，导致无限循环；改为5允许货物贴满层高
            },
            {
                'length':   24,
                'width':    41,
                'height':   10,
                'z_offset':  5,
                'item_min': [2, 2, 2],
                'item_max': [12, 20, 5],
            },
        ],
        'valid_volume':     24 * 36 * 5 + 24 * 41 * 10,   # = 14,160
        'target_avg_items': 20,
    },

    'pmc_md11f_md': {
        # 收角型，主货舱（集装板）
        # 实际尺寸：317 × 243 × 244 cm → 离散：32 × 24 × 24
        # 轮廓拐点：
        #   拐点1：(238, 164) → 高度164cm（离散16）以下宽度238cm（离散24）
        #   拐点2：(175, 244) → 高度164~244cm（离散16~24）宽度175cm（离散18）
        # 下层：32 × 24 × 16（高度0~16，全宽）
        # 上层：32 × 18 ×  8（高度16~24，收角后宽度175cm→离散18）
        'layers': [
            {
                'length':   32,
                'width':    24,
                'height':   16,
                'z_offset':  0,
                'item_min': [2, 2, 2],
                'item_max': [16, 12, 8],
            },
            {
                'length':   32,
                'width':    18,
                'height':    8,
                'z_offset': 16,
                'item_min': [2, 2, 2],
                'item_max': [16,  9, 4],
            },
        ],
        'valid_volume':     32 * 24 * 16 + 32 * 18 * 8,   # = 16,896
        'target_avg_items': 25,
    },

    'pge_md11f_md': {
        # 收角型，主货舱（集装板，大型）
        # 实际尺寸：605 × 243 × 238 cm → 离散：61 × 24 × 24
        # 轮廓拐点与 pmc_md11f_md 相同：
        #   拐点1：(238, 164) → 离散(24, 16)
        #   拐点2：(175, 244) → 离散(18, 24)（实际高238→离散24取近似）
        # 下层：61 × 24 × 16（高度0~16，全宽）
        # 上层：61 × 18 ×  8（高度16~24，收角后宽度）
        'layers': [
            {
                'length':   61,
                'width':    24,
                'height':   16,
                'z_offset':  0,
                'item_min': [2, 2, 2],
                'item_max': [30, 12, 8],
            },
            {
                'length':   61,
                'width':    18,
                'height':    8,
                'z_offset': 16,
                'item_min': [2, 2, 2],
                'item_max': [30,  9, 4],
            },
        ],
        'valid_volume':     61 * 24 * 16 + 61 * 18 * 8,   # = 32,208
        'target_avg_items': 35,
    },
}


# ============================================================
# 全局训练参数
# ============================================================
DATA_SCALE          = 10000   # 每种集装器生成的样本数
SPACE_FREE_NUM_MAX  = 5       # 空闲空间列表最大参与切割数量
T_MAX               = 500     # 单次切割最大尝试次数
SPACE_MANAGE_METHOD = 'simple3'  # 空间管理方法：'corner' 或 'simple3'
ITEM_NUM_MAX        = 50      # 货物顺序打乱的滑动窗口大小

# 自适应p值参数
P_INIT              = 0.5     # 切割概率初始值
P_MAX               = 0.95    # 切割概率上限
P_MIN               = 0.05    # 切割概率下限
P_STEP              = 0.05    # 每次调整步长
P_ADJUST_INTERVAL   = 50      # 每隔多少个样本调整一次p值


# ============================================================
# 单层随机切割函数
# ============================================================
def cut_one_layer(layer_config, p, space_free_num_max, t_max,
                  space_manage_method='simple3'):
    """
    对单层合法空间进行随机切割，返回该层的货物列表。
    货物的 z 坐标为层内局部坐标（调用后需加 z_offset）。

    Args:
        layer_config      : 单层参数字典（length/width/height/z_offset/item_min/item_max）
        p                 : 不切割概率（越大货物越少越大）
        space_free_num_max: 空闲空间列表最大参与切割数
        t_max             : 最大尝试次数
        space_manage_method: 空间管理方法

    Returns:
        item : 该层货物列表（Item 对象），z 坐标已加 z_offset
    """
    L        = layer_config['length']
    W        = layer_config['width']
    H        = layer_config['height']
    z_offset = layer_config['z_offset']
    item_min = layer_config['item_min']
    item_max = layer_config['item_max']
    space_size = (L, W, H)

    # 初始化空闲空间和占用状态
    space_free  = [SpaceFree(0, 0, 0, L, W, H)]
    space_state = np.zeros((L, W, H))
    item        = []
    t           = 0
    tag         = 1

    while tag:
        t += 1
        if len(space_free) == 0:
            tag = 0
            break

        # 随机选取一个空闲空间进行切割
        space_free_id = np.random.randint(
            0, min(len(space_free), space_free_num_max)
        )

        # 对长、宽、高三个方向分别决定是否切割（逻辑与原代码完全相同）
        dims   = [space_free[space_free_id].length,
                  space_free[space_free_id].width,
                  space_free[space_free_id].height]
        result = []
        for i in range(3):
            if dims[i] >= item_min[i] * 2:
                if p < np.random.rand():
                    # 切割：在约束范围内随机确定切割位置
                    val = np.random.randint(
                        item_min[i],
                        min(item_max[i],
                            dims[i] - item_min[i],
                            dims[i]) + 1
                    )
                else:
                    # 不切割：在约束范围内尽量填满该方向
                    val = min(dims[i], item_max[i])
                    if val < item_min[i]:
                        val = dims[i]
            else:
                # 空间太小无法再切割，直接使用全部尺寸
                val = dims[i]
            result.append(val)
        length, width, height = result

        # 回滚机制：记录切割前状态
        item_temp = deepcopy(item)
        item.append(Item(length, width, height))
        item[-1].space_free_id = space_free_id

        # 稳定性与可行性检查（直接复用原函数）
        can_place, best_rotation = can_place_item(
            space_size, item, len(item) - 1,
            space_free, space_free_id, space_state
        )
        if not can_place:
            item = deepcopy(item_temp)
            if t < t_max:
                continue
            else:
                break
        else:
            item[-1].length = best_rotation[0]
            item[-1].width  = best_rotation[1]
            item[-1].height = best_rotation[2]

        # 放置货物，更新空闲空间（直接复用原函数）
        space_free_new, _, _, space_state_new = place_item(
            item, len(item) - 1,
            space_free, space_free_id,
            space_state, method=space_manage_method
        )

        # 空闲空间尺寸约束检查（与原代码相同）
        bad = any(
            obj.length < item_min[0] or
            obj.width  < item_min[1] or
            obj.height < item_min[2]
            for obj in space_free_new
        )
        if bad:
            item = deepcopy(item_temp)
            if t < t_max:
                continue
            else:
                break

        space_free  = space_free_new
        space_state = space_state_new

    # 关键步骤：将该层货物的 z 坐标转换为集装器全局坐标
    for it in item:
        it.z += z_offset

    return item


# ============================================================
# 单种集装器数据生成函数
# ============================================================
def generate_one_container(container_type, config, data_scale,
                            space_free_num_max, t_max,
                            space_manage_method, item_num_max,
                            p_init, p_max, p_min, p_step, p_adjust_interval,
                            save_dir):
    """
    为指定集装器类型生成 data_scale 个训练样本，保存为 Excel 文件。
    """
    print(f'\n{"=" * 60}')
    print(f'开始生成集装器类型：{container_type}')
    print(f'目标样本数：{data_scale}')
    print(f'合法可用体积：{config["valid_volume"]}')
    print(f'目标平均货物数：{config["target_avg_items"]}')
    print(f'{"=" * 60}')

    time_begin = time.time()

    p                  = p_init
    target_avg_items   = config['target_avg_items']
    valid_volume       = config['valid_volume']
    layers             = config['layers']

    example_id         = 0
    data_all           = []
    item_count_history = []

    while example_id < data_scale:

        # ---- 分层切割 ----
        all_items = []
        valid     = True

        for layer_config in layers:
            layer_items = cut_one_layer(
                layer_config, p,
                space_free_num_max, t_max,
                space_manage_method
            )
            if not layer_items:
                valid = False
                break
            all_items.extend(layer_items)

        if not valid:
            continue

        # ---- 体积验证：所有货物体积之和必须等于集装器合法可用体积 ----
        total_vol = sum(
            it.length * it.width * it.height for it in all_items
        )
        if total_vol != valid_volume:
            continue

        # ---- 货物尺寸约束验证 ----
        size_valid = True
        for layer_config in layers:
            z_off    = layer_config['z_offset']
            z_top    = z_off + layer_config['height']
            l_min, w_min, h_min = layer_config['item_min']
            l_max, w_max, h_max = layer_config['item_max']
            for it in all_items:
                # 判断该货物属于哪一层（按z_offset归属）
                if z_off <= it.z < z_top:
                    if (it.length < l_min or it.length > l_max or
                        it.width  < w_min or it.width  > w_max or
                        it.height < h_min or it.height > h_max):
                        size_valid = False
                        break
            if not size_valid:
                break
        if not size_valid:
            continue

        # ---- 样本接受 ----
        example_id += 1
        item_count_history.append(len(all_items))

        # ---- 自适应调整p值 ----
        if example_id % p_adjust_interval == 0:
            avg_count = np.mean(item_count_history)
            print(f'[{container_type}][{example_id}/{data_scale}] '
                  f'平均货物数: {avg_count:.2f} / 目标: {target_avg_items}, '
                  f'p: {p:.2f}')
            if avg_count > target_avg_items and p < p_max:
                p = min(p_max, p + p_step)
                print(f'  → 货物过多，增大 p 为 {p:.2f}')
            elif avg_count < target_avg_items and p > p_min:
                p = max(p_min, p - p_step)
                print(f'  → 货物过少，减小 p 为 {p:.2f}')

        print(f'[{container_type}] 第 {example_id} 个样本生成成功，'
              f'货物数：{len(all_items)}')

        # ---- 随机打乱货物到达顺序（滑动窗口机制，与原代码完全相同）----
        if len(all_items) <= item_num_max:
            order = []
            item_unplaced_order_temp = get_item_order(all_items, "random")
            item_unplaced_order      = deepcopy(item_unplaced_order_temp)
            for i in range(len(all_items)):
                idx = item_unplaced_order.index(i)
                order.append(idx)
                del item_unplaced_order[idx]
        else:
            order = []
            item_unplaced_order_temp = get_item_order(all_items, "random")
            item_unplaced_order      = deepcopy(item_unplaced_order_temp)
            for i in range(len(all_items)):
                idx = item_unplaced_order.index(i)
                if idx >= item_num_max:
                    temp1 = [
                        index for index, value
                        in enumerate(item_unplaced_order[0:item_num_max])
                        if value > i
                    ]
                    if len(temp1) > 0:
                        temp2 = np.random.randint(0, len(temp1))
                        idx2  = temp1[temp2]
                        temp3 = item_unplaced_order_temp.index(
                            item_unplaced_order[idx2]
                        )
                        item_unplaced_order[idx], item_unplaced_order[idx2] = (
                            item_unplaced_order[idx2], item_unplaced_order[idx]
                        )
                        idx  = idx2
                        temp4 = item_unplaced_order_temp.index(i)
                        item_unplaced_order_temp[temp4], item_unplaced_order_temp[temp3] = (
                            item_unplaced_order_temp[temp3], item_unplaced_order_temp[temp4]
                        )
                    else:
                        if item_num_max > 0:
                            idx2  = np.random.randint(0, item_num_max)
                            temp3 = item_unplaced_order_temp.index(
                                item_unplaced_order[idx2]
                            )
                            item_unplaced_order[idx], item_unplaced_order[idx2] = (
                                item_unplaced_order[idx2], item_unplaced_order[idx]
                            )
                            idx  = idx2
                            temp4 = item_unplaced_order_temp.index(i)
                            item_unplaced_order_temp[temp4], item_unplaced_order_temp[temp3] = (
                                item_unplaced_order_temp[temp3], item_unplaced_order_temp[temp4]
                            )
                order.append(idx)
                del item_unplaced_order[idx]

        # ---- 导出结果（格式与原代码完全相同）----
        item_new = [
            [
                example_id,
                item_unplaced_order_temp[idx],                        # 1: 货物序号
                all_items[item_unplaced_order_temp[idx]].length,      # 2: 长
                all_items[item_unplaced_order_temp[idx]].width,       # 3: 宽
                all_items[item_unplaced_order_temp[idx]].height,      # 4: 高
                all_items[item_unplaced_order_temp[idx]].x,           # 5: 起始X
                all_items[item_unplaced_order_temp[idx]].y,           # 6: 起始Y
                all_items[item_unplaced_order_temp[idx]].z,           # 7: 起始Z（全局）
                i,                                                     # 8: 选择货物的编号
                all_items[item_unplaced_order_temp[idx]].space_free_id,  # 9: 空闲空间编号
                0,                                                     # 10: 空闲空间最大值（分层不统计）
            ]
            for idx, i in enumerate(order)
        ]
        data_all.extend(item_new)

    # ---- 写入 Excel ----
    head = [
        "0数据集编号",
        "1货物序号",
        "2长",
        "3宽",
        "4高",
        "5起始X",
        "6起始Y",
        "7起始Z（全局坐标）",
        "8选择货物的编号",
        "9货物选择空闲空间的编号",
        "10空闲空间的最大值",
    ]
    filename = f'数据_{container_type}_irregular.xlsx'
    save_result(
        filename, head, data_all,
        f'规模{data_scale}', save_dir
    )

    # ---- 统计信息 ----
    time_end = time.time()
    elapsed  = time_end - time_begin
    avg_all  = np.mean(item_count_history)

    # 前80%和后20%平均货物数
    n80       = int(len(item_count_history) * 0.8)
    avg_80    = np.mean(item_count_history[:n80]) if n80 > 0 else 0
    avg_20    = np.mean(item_count_history[n80:]) if n80 < len(item_count_history) else 0

    stats_data = [
        ['统计项', '数值'],
        ['总样本数',               len(item_count_history)],
        ['所有样本平均货物数量',   avg_all],
        ['前80%样本平均货物数量',  avg_80],
        ['后20%样本平均货物数量',  avg_20],
        ['目标平均货物数量',       target_avg_items],
        ['最终p值',                p],
        ['合法可用体积',           valid_volume],
        ['生成耗时（秒）',         round(elapsed, 2)],
    ]
    save_result(
        filename, stats_data[0], stats_data[1:],
        '数据参数', save_dir
    )

    print(f'\n[{container_type}] 生成完成！')
    print(f'  样本数：{example_id}')
    print(f'  平均货物数：{avg_all:.2f}  （目标：{target_avg_items}）')
    print(f'  前80%平均：{avg_80:.2f}  后20%平均：{avg_20:.2f}')
    print(f'  最终p值：{p:.2f}')
    print(f'  耗时：{elapsed / 60:.2f} 分钟')
    print(f'  已保存至：{os.path.join(save_dir, filename)}')

    return {
        'container_type':   container_type,
        'n_samples':        example_id,
        'avg_items':        avg_all,
        'target_avg_items': target_avg_items,
        'final_p':          p,
        'elapsed_min':      elapsed / 60,
        'filename':         filename,
    }


# ============================================================
# 主函数：依次生成四种集装器的训练数据集
# ============================================================
def main():
    print('=' * 60)
    print('不规则集装器分层随机切割数据生成')
    print('集装器类型：AKE / pmc_F_ld / pmc_md11f_md / pge_md11f_md')
    print(f'每种集装器样本数：{DATA_SCALE}')
    print('=' * 60)

    save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    total_begin = time.time()
    all_stats   = []

    for container_type, config in CONTAINER_CONFIGS.items():
        stats = generate_one_container(
            container_type      = container_type,
            config              = config,
            data_scale          = DATA_SCALE,
            space_free_num_max  = SPACE_FREE_NUM_MAX,
            t_max               = T_MAX,
            space_manage_method = SPACE_MANAGE_METHOD,
            item_num_max        = ITEM_NUM_MAX,
            p_init              = P_INIT,
            p_max               = P_MAX,
            p_min               = P_MIN,
            p_step              = P_STEP,
            p_adjust_interval   = P_ADJUST_INTERVAL,
            save_dir            = save_dir,
        )
        all_stats.append(stats)

    # ---- 汇总打印 ----
    total_elapsed = time.time() - total_begin
    print(f'\n{"=" * 60}')
    print('全部集装器数据生成完成！汇总：')
    print(f'{"=" * 60}')
    print(f'{"集装器类型":<20} {"样本数":>8} {"平均货物数":>10} '
          f'{"目标货物数":>10} {"最终p值":>8} {"耗时(min)":>10}')
    print('-' * 60)
    for s in all_stats:
        print(f'{s["container_type"]:<20} '
              f'{s["n_samples"]:>8} '
              f'{s["avg_items"]:>10.2f} '
              f'{s["target_avg_items"]:>10} '
              f'{s["final_p"]:>8.2f} '
              f'{s["elapsed_min"]:>10.2f}')
    print(f'{"=" * 60}')
    print(f'总耗时：{total_elapsed / 60:.2f} 分钟')


if __name__ == '__main__':
    main()
