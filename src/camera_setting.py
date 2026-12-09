import cv2
import numpy as np
from .orbit_plt import *
from .save_frame import *
import os

points = []


def mouse_callback(event, x, y, flags, params):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            print(f"点 {len(points)} を指定: ({x}, {y})")


def camera_starting(video_path):
    make_dir(video_path)
    global points
    points = []  
    OUT_WIDTH = 400
    OUT_HEIGHT = 800
    folder,video_stem = get_next_dir_number(video_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cnt = 0
    tracks = {}
    records = []
    dispersion_records = []
    frame_no = 0
    if not cap.isOpened():
        print("動画を開けませんでした")
        return
    ret, frame = cap.read()
    print(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if not ret:
        print("フレームの読み込みに失敗しました")
        return

    WINDOW_NAME = "Select 4 Corners (TL -> TR -> BR -> BL)"
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    print("トレイの4角を [左上 -> 右上 -> 右下 -> 左下] の順でクリックしてください。")
    print("4点選択後、EnterまたはSpaceキーを押すと確定します。")
    cell_dict, All_cells = new_count_cells()  
    # 手動指定のループ
    while True:
        display_img = frame.copy()

        # クリックした点と番号の描画
        for idx, pt in enumerate(points):
            cv2.circle(display_img, pt, 5, (0, 0, 255), -1)
            cv2.putText(
                display_img,
                str(idx + 1),
                (pt[0] + 10, pt[1] + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        # 4点揃ったら青い線で囲む
        if len(points) == 4:
            pts = np.array(points, np.int32).reshape((-1, 1, 2))
            cv2.polylines(display_img, [pts], True, (255, 0, 0), 2)

        # ★2. 毎フレーム描画を更新表示する
        cv2.imshow(WINDOW_NAME, display_img)

        # ★3. 4点揃った状態での確定キー（Enter: 13, Space: 32）待ち
        key = cv2.waitKey(1) & 0xFF
        if len(points) == 4 and (key == 13 or key == 32):
            break
        elif key == 27:  # ESCで中断
            cap.release()
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    src_pts = np.float32(points)
    dst_pts = np.float32(
        [[0, 0], [OUT_WIDTH, 0], [OUT_WIDTH, OUT_HEIGHT], [0, OUT_HEIGHT]]
    )
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    np_list = coverage_rate_setup()
    print("np_list:",np_list.size)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tracks = {}
    save_frame(display_img,str(folder),str(cnt))
    base_frame = cv2.warpPerspective(frame, M, (OUT_WIDTH, OUT_HEIGHT))
    while cap.isOpened():
        ret, frame = cap.read()
        cnt += 1
        if not ret:
            break
        cropped_frame = cv2.warpPerspective(frame, M, (OUT_WIDTH, OUT_HEIGHT))
        cropped_frame, tracks,cell_dict ,np_list= process_frame(cropped_frame, tracks,cell_dic=cell_dict,frame_no=cnt,records=records,dispersion_records=dispersion_records,coverage_grid=np_list)

        cv2.imshow("Cropped & Normalized Frame", cropped_frame)
        save_frame(cropped_frame,str(folder),str(cnt))
        if cv2.waitKey(30) & 0xFF == 27:  # ESCキーで終了
            break

    cap.release()
    cv2.destroyAllWindows()
    plot_trajectories(tracks, OUT_WIDTH, OUT_HEIGHT)
    save_cells_csv(records, f"data/{video_stem}/colored_cells.csv")
    save_frame_dispersion_csv(dispersion_records, f"data/{video_stem}/frame_dispersion.csv")
    ave = cells_ave(cell_dict,fps)
    save_lrt_csv(cell_dict, save_path=f"data/{video_stem}/cell_lrt_summary.csv")
    dispersion = calc_spatial_dispersion(cell_dict)
    print(dispersion)
    print(f"累積分散割合（動画中に一度でも検出）: {dispersion['coverage_percent']}% ({dispersion['visited_cells']}/{All_cells} cells)")
    if dispersion_records:
        mean_frame_coverage = sum(row["coverage_ratio"] for row in dispersion_records) / len(dispersion_records)
        print(f"平均分散割合（各フレームの占有格子率の平均）: {mean_frame_coverage * 100:.2f}% ({len(dispersion_records)} frames)")
        total_bead_detections = sum(row["bead_count"] for row in dispersion_records)
        print(f"総ビーズ検出数（フレームごとの検出数の合計）: {total_bead_detections}")
    if base_frame is not None:
        save_lrt_heatmap(base_frame, cell_dict, key="mean_lrt", save_path=f"data/{video_stem}/lrt_mean_heatmap.png")
        save_lrt_heatmap(base_frame, cell_dict, key="max_lrt", save_path=f"data/{video_stem}/lrt_max_heatmap.png")
    if np_list is not None:
        rate = coverage_rate(np_list)
        print(f"被覆率： {rate:.4f} ({rate:.2%})")
