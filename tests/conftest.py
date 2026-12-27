from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from ml import train as train_module

SPAM = [
    "WINNER!! You have won a £1000 cash prize. Call 09061701461 now to claim",
    "Congratulations you won a free iPhone, click http://win-prize.com to claim",
    "URGENT! Your mobile number has won £2000. Call 09050000327 to claim your prize",
    "FREE entry to win a holiday! Text WIN to 87121 now",
    "You have been selected for a $500 gift card. Claim at www.giftnow.biz",
    "Claim your free ringtone now! Reply YES to 80082",
    "Tebrikler! 5000 TL hediye çeki kazandınız. Hemen tıklayın: bit.ly/odul",
    "Kampanya! Ücretsiz bonus için hemen arayın 0850 123 45 67",
    "Final notice: your prize of £900 is waiting, call 09061743810",
    "Win cash now!!! Text CLAIM to 85023, only £1.50 per msg",
    "Free msg: you won a lottery of $10,000. Send your details to claim",
    "Hediye kazandınız! Linke tıklayıp kodunuzu alın www.hediye-kazan.xyz",
] * 2
HAM = [
    "Hey, are we still on for lunch tomorrow?",
    "Can you pick up some milk on the way home",
    "I'll be late tonight, don't wait for me",
    "Happy birthday mate, have a great day",
    "Did you finish the report for the meeting",
    "Ok see you at the station at 7",
    "Akşam 7'de annemlerde buluşalım mı?",
    "Toplantı yarın saat 10'a ertelendi",
    "Thanks for dinner yesterday, it was lovely",
    "Where are you? We're waiting outside",
    "Call me when you get this, nothing urgent",
    "Eve gelirken ekmek alır mısın",
] * 2


# Testler geliştiricinin .env dosyasını okumasın: gerçek SMS ya da e-postaya bağlanabilir.
Settings.model_config["env_file"] = None


@pytest.fixture(scope="session")
def tiny_frame() -> pd.DataFrame:
    rows = [(t, "spam") for t in SPAM] + [(t, "ham") for t in HAM]
    rows = [(f"{t} #{i}", label) for i, (t, label) in enumerate(rows)]
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["source"] = "test"
    return df


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, tiny_frame):
    d = tmp_path_factory.mktemp("model")
    train_module.train(
        model_path=d / "model.joblib",
        metadata_path=d / "metadata.json",
        frame=tiny_frame,
        verbose=False,
    )
    return d


@pytest.fixture
def settings(model_dir, tmp_path) -> Settings:
    return Settings(
        model_path=model_dir / "model.joblib",
        metadata_path=model_dir / "metadata.json",
        db_path=tmp_path / "test.db",
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings), base_url="http://localhost") as c:
        yield c
