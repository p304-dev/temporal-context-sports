"""R1: download SoccerNet-v2 ResNET PCA512 features and Labels-v2.json. No video.

python -m src.download --data_dir data/SoccerNet --smoke   # 3 games, one per split
python -m src.download --data_dir /content/SoccerNet   # train/valid/test (Colab local disk)
"""
import argparse

from SoccerNet.Downloader import SoccerNetDownloader
from SoccerNet.utils import getListGames

from src import data

FILES = ["1_ResNET_TF2_PCA512.npy", "2_ResNET_TF2_PCA512.npy", data.LABEL_FILE]
SPLITS = ("train", "valid", "test")


def download(data_dir, smoke=False):
    """Fetch the files, then check every expected game is complete (R1a)."""
    d = SoccerNetDownloader(LocalDirectory=str(data_dir))
    if smoke:
        for split in SPLITS:
            # getListGames joins with os.sep; Hugging Face file patterns need "/".
            d.downloadGame(game=getListGames(split)[0].replace("\\", "/"), files=FILES, spl=split)
    else:
        d.downloadGames(files=FILES, split=list(SPLITS))
    return {s: data.list_games(data_dir, s, smoke) for s in SPLITS}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--smoke", action="store_true", help="first game of each split only")
    a = p.parse_args(argv)
    games = download(a.data_dir, a.smoke)
    print({s: len(g) for s, g in games.items()})


if __name__ == "__main__":
    main()
