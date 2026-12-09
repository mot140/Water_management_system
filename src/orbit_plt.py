import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
import os

ROWS, COLS = None , None
test_list = []


def new_count_cells():
    All_cells = ROWS * COLS
    dict_cells = {}
    for ROW in range(ROWS):
        for COL in range(COLS):
            dict_cells[(ROW, COL)] = {
                "con": 0,
                "ave": 0,
                "sec": 0,
                "mean_lrt": 0,
                "max_lrt": 0,
                # ↓ LRT（連続滞在フレーム数）計測用に追記
                "lrt_frames": [],
                "active_beads": {},
            }
    print("dict_cells:", dict_cells)
    return dict_cells, All_cells


def blue_detect(img):
    """淡い水色・半透明ビーズも拾えるように調整したHSV抽出"""
    # 彩度(S)の下限を 50 -> 20 に下げて淡い水色を拾う
    Blue_MIN = np.array([80, 20, 40])
    Blue_Max = np.array([140, 255, 255])
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv_img, Blue_MIN, Blue_Max)

    # 1. 小さなゴミを除去（オープニング）
    kernel_open = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    # 2. ビーズ中心の白い光反射（穴あき）を埋める（クロージング）
    kernel_close = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    return mask


def get_centers(binary_img, min_area=15, min_dist=18):
    """
    くっついたビーズを分離しつつ、淡く検出されたビーズも取りこぼさない中心検出
    ※画像サイズを見る限りビーズ1個の直径が約25〜35pxあるため、min_distの初期値を18に設定
    """
    nlabels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_img)
    clean_mask = np.zeros_like(binary_img)
    for i in range(1, nlabels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean_mask[labels == i] = 255

    if np.count_nonzero(clean_mask) == 0:
        return []

    # 距離変換
    dist = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)

    # 局所最大値（ビーズ直径の6〜7割程度のカーネルでピークを探す）
    kernel_size = int(min_dist)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    local_max = (dist == cv2.dilate(dist, kernel))

    # 全体の最大値(dist.max())に引っ張られないよう、固定の最小半径(2.0px以上)で判定
    peaks = local_max & (dist >= 2.0)

    peak_labels, _, _, centroids = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))

    detected_centers = []
    for i in range(1, peak_labels):
        cx = int(centroids[i][0])
        cy = int(centroids[i][1])
        detected_centers.append((cx, cy))

    return detected_centers


def cell_rect(r, c, w, h, rows=None, cols=None):
    """セル(r, c)の画素範囲 (x1, y1, x2, y2) を返す"""
    rows = ROWS if rows is None else rows
    cols = COLS if cols is None else cols
    x1, x2 = c * w // cols, (c + 1) * w // cols - 1
    y1, y2 = r * h // rows, (r + 1) * h // rows - 1
    return x1, y1, x2, y2


def save_cells_csv(records, save_path="data/colored_cells.csv"):
    """
    塗ったセルの座標をCSVに出力する。
    records: [{"frame": int, "row": int, "col": int, "x1": .., "y1": .., "x2": .., "y2": ..}, ...]
    """
    if not records:
        print("【警告】記録されたセルがないため、CSVを出力しません。")
        return

    fieldnames = ["frame", "row", "col", "x1", "y1", "x2", "y2"]
    # utf-8-sig: Excelで開いても文字化けしない
    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"塗ったセルの座標をCSVに保存しました: {save_path} ({len(records)}行)")


def touched_cells(cx, cy, w, h, rows=None, cols=None, radius=5):
    """
    center(cx, cy)を中心とする半径 radius の円に触れている格子セル (r, c) のリストを返す。
    radius=0 の場合は center を含むセル1つだけ。
    """
    rows = ROWS if rows is None else rows
    cols = COLS if cols is None else cols
    cells = []

    # 候補となるセルの範囲（円の外接矩形がかかる行・列）
    c_min = max((cx - radius) * cols // w, 0)
    c_max = min((cx + radius) * cols // w, cols - 1)
    r_min = max((cy - radius) * rows // h, 0)
    r_max = min((cy + radius) * rows // h, rows - 1)

    for r in range(r_min, r_max + 1):
        y1, y2 = r * h // rows, (r + 1) * h // rows - 1
        for c in range(c_min, c_max + 1):
            x1, x2 = c * w // cols, (c + 1) * w // cols - 1

            # セル矩形上で center に最も近い点までの距離
            nx = min(max(cx, x1), x2)
            ny = min(max(cy, y1), y2)
            if np.hypot(cx - nx, cy - ny) <= radius:
                cells.append((r, c))

    return cells


def fill_cells(frame, centers, rows=None, cols=None, color=(0, 255, 0), alpha=0.4, touch_radius=5):
    """
    center座標に触れている格子セルを塗りつぶす。
    :return: 着色後のframe, 着色されたセルの集合 {(r, c), ...}
    """
    rows = ROWS if rows is None else rows
    cols = COLS if cols is None else cols
    h, w = frame.shape[:2]
    overlay = frame.copy()
    colored_cells = set()

    for cx, cy in centers:
        if not (0 <= cx < w and 0 <= cy < h):
            continue

        for r, c in touched_cells(cx, cy, w, h, rows, cols, touch_radius):
            if (r, c) in colored_cells:
                continue
            colored_cells.add((r, c))

            x1, x2 = c * w // cols, (c + 1) * w // cols - 1
            y1, y2 = r * h // rows, (r + 1) * h // rows - 1
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    result = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    test_list.append(len(colored_cells))
    return result, colored_cells


def draw_grid_lines(frame, rows=None, cols=None, color=(0, 0, 255), thickness=1):
    """格子線を frame に直接描画する"""
    rows = ROWS if rows is None else rows
    cols = COLS if cols is None else cols
    h, w = frame.shape[:2]

    for r in range(rows + 1):
        y = min(r * h // rows, h - 1)
        cv2.line(frame, (0, y), (w - 1, y), color, thickness)

    for c in range(cols + 1):
        x = min(c * w // cols, w - 1)
        cv2.line(frame, (x, 0), (x, h - 1), color, thickness)

    return frame


def drawOrbit(tracks, frame):
    """保存されているすべてのビーズ軌跡を画面に描画"""
    for bead_id, history in tracks.items():
        if len(history) > 1:
            pts = np.array(history, np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=False, color=(0, 255, 255), thickness=2)

        current_pt = history[-1]
        cv2.circle(frame, current_pt, 5, (0, 255, 0), thickness=-1)


def plot_trajectories(tracks, width=400, height=800, save_path="data/bead_trajectories.png"):
    """ビーズの全軌跡を Matplotlib で描画・保存する"""
    if not tracks:
        print("【警告】軌跡データ (tracks) が空のため、グラフを描画できません。")
        return

    plt.figure(figsize=(6, 10))
    plt.xlim(0, width)
    plt.ylim(height, 0)

    valid_beads = 0
    for bead_id, history in tracks.items():
        if len(history) < 3:
            continue

        xs = [pt[0] for pt in history]
        ys = [pt[1] for pt in history]

        plt.plot(xs, ys, alpha=0.7, linewidth=2, label=f"Bead #{bead_id}")
        plt.scatter(xs[0], ys[0], color="green", s=30, zorder=5)
        plt.scatter(xs[-1], ys[-1], color="red", marker="x", s=50, zorder=5)
        valid_beads += 1

    plt.title(f"Bead Trajectories (Total: {valid_beads} beads)", fontsize=12, weight="bold")
    plt.xlabel("X Position (px)")
    plt.ylabel("Y Position (px)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"軌跡グラフを保存しました: {save_path}")
    plt.show()


# ↓ 新しく追記したLRT更新用ヘルパー関数
def update_lrt_frames(cell_dic, active_beads_cells):
    """
    各ビーズのセル進入〜脱出を追跡し、連続滞在フレーム数を記録する
    active_beads_cells: {bead_id: {(r, c), ...}}
    """
    for (r, c), info in cell_dic.items():
        active = info["active_beads"]
        next_active = {}
        for bead_id, stay_frames in active.items():
            if bead_id in active_beads_cells and (r, c) in active_beads_cells[bead_id]:
                next_active[bead_id] = stay_frames + 1
            else:
                info["lrt_frames"].append(stay_frames)
        info["active_beads"] = next_active

    for bead_id, cells in active_beads_cells.items():
        for (r, c) in cells:
            if bead_id not in cell_dic[(r, c)]["active_beads"]:
                cell_dic[(r, c)]["active_beads"][bead_id] = 1


def process_frame(img, tracks, cell_dic: dict, 
                  max_distance=40, 
                  draw_orbit=False, 
                  show_grid=True, 
                  touch_radius=5, 
                  frame_no=0, 
                  records=None, 
                  dispersion_records=None,
                  coverage_grid = None):
    """1フレームごとの検出・格子の塗りつぶし・格子線表示・トラッキング"""
    mask = blue_detect(img)
    centers = get_centers(mask)
    h, w = img.shape[:2]

    if dispersion_records is not None:
        frame_counts = np.zeros((ROWS, COLS), dtype=np.int64)
        for cx, cy in centers:
            if 0 <= cx < w and 0 <= cy < h:
                col = min(cx * COLS // w, COLS - 1)
                row = min(cy * ROWS // h, ROWS - 1)
                frame_counts[row, col] += 1
        dispersion_records.append(calc_dispersion_metrics(frame_counts, frame_no))

    # centerに触れている格子セルを塗る
    img, colored_cells = fill_cells(img, centers, touch_radius=touch_radius)
    if coverage_grid is not None:
        for r, c in colored_cells:
            coverage_grid = visit_rate(r, c, coverage_grid)
    # ↓ 追加：塗ったセルの座標を記録（行・列の順に並べる）
    if records is not None:
        cell_dic = count_cells(colored_cells, cell_dic)
        for r, c in sorted(colored_cells):
            x1, y1, x2, y2 = cell_rect(r, c, w, h)
            records.append(
                {"frame": frame_no, "row": r, "col": c, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
            )

    # 塗りつぶしの上に格子線を重ねる
    if show_grid:
        draw_grid_lines(img)

    # 簡易トラッキング（前フレームの点と紐付け）
    new_tracks = {}
    used_centers = set()
    active_centers = {}  # ↓ LRT用に今フレーム検出された {bead_id: (cx, cy)} を保持

    for bead_id, history in tracks.items():
        last_pos = history[-1]
        best_dist = float("inf")
        best_idx = -1

        for idx, center in enumerate(centers):
            if idx in used_centers:
                continue
            dist = np.hypot(center[0] - last_pos[0], center[1] - last_pos[1])
            if dist < best_dist and dist < max_distance:
                best_dist = dist
                best_idx = idx

        if best_idx != -1:
            new_tracks[bead_id] = history + [centers[best_idx]]
            used_centers.add(best_idx)
            active_centers[bead_id] = centers[best_idx]
        else:
            new_tracks[bead_id] = history

    next_id = max(tracks.keys(), default=-1) + 1
    for idx, center in enumerate(centers):
        if idx not in used_centers:
            new_tracks[next_id] = [center]
            active_centers[next_id] = center
            next_id += 1

    # ↓ 追記：各ビーズごとのセル進入・滞在・脱出を更新
    active_beads_cells = {}
    for bead_id, (cx, cy) in active_centers.items():
        if 0 <= cx < w and 0 <= cy < h:
            active_beads_cells[bead_id] = set(touched_cells(cx, cy, w, h, ROWS, COLS, touch_radius))
    update_lrt_frames(cell_dic, active_beads_cells)

    if draw_orbit:
        drawOrbit(new_tracks, img)

    return img, new_tracks, cell_dic,coverage_grid


def sum_colored_cells(cell_dic):
    """recordsから塗られたセルの総数を返す"""
    sum_dict_value = 0
    for value in cell_dic.values():
        sum_dict_value += value["con"]
    return sum_dict_value


def count_cells(colored_cells, cell_dict):
    """着色されたセルの数を返す"""
    for r, c in colored_cells:
        cell_dict[(r, c)]["con"] += 1
    return cell_dict


def cells_ave(cell_dict, fps):
    """空間比率(ave)・累積滞在秒数(sec)・ラグランジュ滞在時間(mean_lrt, max_lrt)を算出"""
    max_sum = sum_colored_cells(cell_dict)
    fps_val = fps if fps and fps > 0 else 30

    for r, c in cell_dict:
        # 1. 空間比率 (ave) と 累積滞在秒数 (sec)
        if max_sum > 0:
            ave = cell_dict[(r, c)]["con"] / max_sum
            cell_dict[(r, c)]["ave"] += ave
        cell_dict[(r, c)]["sec"] = cell_dict[(r, c)]["con"] / fps_val

        # 2. ↓ 追記：ラグランジュ滞留時間 (mean_lrt, max_lrt) の確定
        # 動画終了時点でセル内に残っていたビーズの滞在フレームも確定リストへ追加
        for stay_frames in cell_dict[(r, c)]["active_beads"].values():
            cell_dict[(r, c)]["lrt_frames"].append(stay_frames)
        cell_dict[(r, c)]["active_beads"].clear()

        lrt_list = cell_dict[(r, c)]["lrt_frames"]
        if lrt_list:
            cell_dict[(r, c)]["mean_lrt"] = float(np.mean(lrt_list)) / fps_val
            cell_dict[(r, c)]["max_lrt"] = float(np.max(lrt_list)) / fps_val
        else:
            cell_dict[(r, c)]["mean_lrt"] = 0.0
            cell_dict[(r, c)]["max_lrt"] = 0.0

    return cell_dict


# ↓ 新しく追記したCSV出力・ヒートマップ描画関数
def save_lrt_csv(cell_dict, save_path="data/cell_lrt_summary.csv"):
    """各セルの滞留指標（con, ave, sec, mean_lrt, max_lrt）をCSVに保存する"""
    fieldnames = ["row", "col", "con", "pass_count", "ave", "sec", "mean_lrt", "max_lrt"]
    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (r, c), val in sorted(cell_dict.items()):
            writer.writerow({
                "row": r,
                "col": c,
                "con": val["con"],
                "pass_count": len(val["lrt_frames"]),
                "ave": round(val["ave"], 6),
                "sec": round(val["sec"], 3),
                "mean_lrt": round(val["mean_lrt"], 3),
                "max_lrt": round(val["max_lrt"], 3),
            })
    print(f"滞留指標CSVを保存しました: {save_path}")


def save_lrt_heatmap(base_frame, cell_dict, key="mean_lrt", alpha=0.55, save_path="lrt_heatmap.png"):
    """
    指定したキー（"mean_lrt", "max_lrt", "sec" など）のヒートマップを元画像に重ねて保存する
    """
    h, w = base_frame.shape[:2]
    val_grid = np.zeros((ROWS, COLS), dtype=np.float32)
    mask_grid = np.zeros((ROWS, COLS), dtype=np.uint8)

    for (r, c), val in cell_dict.items():
        val_grid[r, c] = val[key]
        if val["con"] > 0:
            mask_grid[r, c] = 1

    max_val = float(val_grid.max())
    if max_val == 0:
        print(f"【警告】{key} のデータがすべて0のため、ヒートマップを出力しません。")
        return

    norm_grid = np.uint8(np.clip((val_grid / max_val) * 255, 0, 255))
    colored_grid = cv2.applyColorMap(norm_grid, cv2.COLORMAP_JET)

    heatmap_img = cv2.resize(colored_grid, (w, h), interpolation=cv2.INTER_NEAREST)
    active_mask = cv2.resize(mask_grid, (w, h), interpolation=cv2.INTER_NEAREST)

    blended = cv2.addWeighted(heatmap_img, alpha, base_frame, 1 - alpha, 0)
    output_frame = base_frame.copy()
    output_frame[active_mask == 1] = blended[active_mask == 1]

    # ↓ ax を明示的に指定してカラーバーを描画
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB))

    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=0, vmax=max_val))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{key} (sec)", fontsize=11)

    ax.set_title(f"Residence Heatmap ({key})", fontsize=13, weight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"ヒートマップを保存しました: {save_path}")

def calc_dispersion_metrics(counts, frame_no=None):
    """格子上のビーズ数から、均等度・変動係数・カバー率を算出する。"""
    counts = np.asarray(counts, dtype=np.float64).ravel()
    total_cells = len(counts)
    total_beads = float(np.sum(counts))
    visited_cells = int(np.count_nonzero(counts > 0))
    coverage_ratio = visited_cells / total_cells if total_cells else 0.0

    if total_beads == 0 or total_cells == 0:
        evenness = 0.0
        cv = 0.0
    else:
        mean_val = float(np.mean(counts))
        std_val = float(np.std(counts))
        cv = std_val / mean_val if mean_val > 0 else 0.0
        probs = counts[counts > 0] / total_beads
        entropy = -float(np.sum(probs * np.log(probs)))
        max_entropy = float(np.log(total_cells))
        evenness = entropy / max_entropy if max_entropy > 0 else 0.0

    result = {
        "bead_count": int(total_beads),
        "evenness": round(float(evenness), 4),
        "cv": round(float(cv), 4),
        "coverage_ratio": round(float(coverage_ratio), 4),
        "visited_cells": visited_cells,
    }
    if frame_no is not None:
        result = {"frame": int(frame_no), **result}
    return result


def save_frame_dispersion_csv(records, save_path="data/frame_dispersion.csv"):
    """フレームごとのビーズ分散度をCSVに保存する。"""
    fieldnames = ["frame", "bead_count", "evenness", "cv", "coverage_ratio", "visited_cells"]
    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"フレームごとの分散度を保存しました: {save_path}")


# 分散度算出
def calc_spatial_dispersion(cell_dict: dict):
    counts = np.array([val["con"] for val in cell_dict.values()], dtype=np.float64)
    total_cells = len(counts)
    total_hits = np.sum(counts)
    print(total_hits)
    if total_hits == 0:
        return {
            "evenness": 0.0,
            "cv": 0.0,
            "coverage_ratio": 0.0,
            "coverage_percent": 0.0,
            "visited_cells": 0,
        }

    # 1回以上通過したセル数とカバー率を算出
    visited_cells = np.count_nonzero(counts > 0)
    coverage_ratio = visited_cells / total_cells

    # 変動係数 (CV)
    mean_val = np.mean(counts)
    print(mean_val)
    std_val = np.std(counts)
    cv = std_val / mean_val if mean_val > 0 else 0.0

    # 正規化シャノンエントロピー (均等度)
    probs = counts[counts > 0] / total_hits
    entropy = -np.sum(probs * np.log(probs))
    max_entropy = np.log(total_cells)
    evenness = entropy / max_entropy if max_entropy > 0 else 0.0

    return {
        "evenness": round(float(evenness), 4),             # 均等度 (0~1, 高いほど分散)
        "cv": round(float(cv), 4),                         # 変動係数 (低いほど分散)
        "coverage_ratio": round(float(coverage_ratio), 4), # 通過セル率 (0~1)
        "coverage_percent": round(float(coverage_ratio * 100), 2), # 動画全体の分散割合 (%)
        "visited_cells": int(visited_cells),               # 通過したセル数
    }
def coverage_rate_setup(x = None, y = None):
    if x == None:
        x = ROWS
    if y == None:

        y = COLS
    return np.zeros((x,y),dtype=np.int32)

def visit_rate(x , y , np_list):
    np_list[x,y] = 1
    return np_list

def coverage_rate(np_list):
    rate = np.count_nonzero(np_list == 1)
    return rate / np_list.size

if __name__ == '__main__':
    # テストコード
    np_list = coverage_rate_setup(4,4)
    np_list = visit_rate(2,3,np_list)
    np_list = visit_rate(1,2,np_list)
    print("被覆率:",coverage_rate(np_list))
