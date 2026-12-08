# 참조 클립 (필수)

타깃 화자의 3~30초 클립을 여기에 넣으세요 (wav/flac, 16 kHz 이상). 여러 개 권장(3~10개).

    data/reference/clip01.wav
    data/reference/clip01.txt   # 같은 이름의 전사(선택; 없으면 Whisper 로 자동 전사)

SFT 까지 하려면 같은 화자의 클립 2개 이상을 data/speaker/ 에 같은 형식으로 넣고 .env 의 SFT_ENABLED=true 로 바꾸세요.
