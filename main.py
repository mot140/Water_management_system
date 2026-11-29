from src.camera_setting import camera_starting
from setup import setup
import glob


def ask_model_settings():
    """Ask for the model dimensions and grid divisions before processing starts."""
    from src import orbit_plt

    while True:
        try:
            width = float(input("モデルの幅（mm）: "))
            height = float(input("モデルの高さ（mm）: "))
            cols = int(input("横方向の分割数: "))
            rows = int(input("縦方向の分割数: "))
            if width <= 0 or height <= 0 or rows <= 0 or cols <= 0:
                raise ValueError
        except ValueError:
            print("幅・高さ・分割数には正の数を入力してください。")
            continue
        orbit_plt.ROWS, orbit_plt.COLS = rows, cols
        print(f"設定: {width:g} × {height:g} mm、格子 {rows} × {cols}")
        return

def main():
    setup()
    ask_model_settings()
    files = read_video_path_list()
    print("Files to process:", files)
    for file in files:
        camera_starting(file)

def read_video_path_list():
    files = glob.glob("mov/*.MOV")
    return files

if __name__ == "__main__":
    main()
