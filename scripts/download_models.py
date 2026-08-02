import pathlib
import urllib.request


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    urls = {
        "MobileNetSSD_deploy.prototxt": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt",
        "MobileNetSSD_deploy.caffemodel": "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel",
    }
    for name, url in urls.items():
        path = models / name
        if path.exists():
            print(f"Already exists {path} ({path.stat().st_size} bytes)")
            continue
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, path)
        print(f"Downloaded {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
