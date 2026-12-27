from ml.dataset import download_dataset, download_turkish_dataset

if __name__ == "__main__":
    download_dataset()
    try:
        download_turkish_dataset()
    except OSError as exc:
        print(f"Türkçe veri seti indirilemedi ({exc}); eğitim onsuz da çalışır.")
