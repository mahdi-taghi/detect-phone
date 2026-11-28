import argparse

import config


def main():
    parser = argparse.ArgumentParser(description="Run the local phone-in-hand webcam demo.")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Camera device index (default: 0)")
    args = parser.parse_args()

    from src.app import PhoneMonitorApp

    try:
        PhoneMonitorApp().run(args.camera)
    except (FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
