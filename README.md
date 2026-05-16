# ATC Stream Voice Recognition

Серверный MVP для распознавания русской речи из `RTP over UDP`.

Сервис:
- принимает RTP-пакеты по UDP;
- разделяет параллельные потоки по ключу `ip:port:ssrc`;
- держит rolling buffer по каждой сессии;
- периодически прогоняет буфер через `faster-whisper`;
- сохраняет текущий текст по каждой сессии в отдельную папку;
- отдаёт простой веб-интерфейс для просмотра сессий и накопленного текста.

## Быстрый старт

### 1. Установка зависимостей

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

### 2. Подготовка `.env`

Скопируйте файл `.env.example` в `.env`:

```powershell
cp .env.example .env
```

При необходимости отредактируйте значения в `.env`.

### 3. Поднять только ASR

Этот режим поднимает только сервис распознавания, который ждёт RTP-пакеты на UDP-порту из `.env`.

```powershell
docker compose up -d --build asr
```

После старта:
- сайт будет доступен на `http://127.0.0.1:8000/`;
- health будет доступен на `http://127.0.0.1:8000/health`;
- ASR будет ждать RTP на порту `RTP_PORT` из `.env`.

### 4. Тест с одним аудиофайлом

```powershell
.\.venv\Scripts\python.exe tools\send_rtp_wav.py --host 127.0.0.1 --port 5004 --codec slin16 --source-port 41000 --stream <path-to-audio-file.wav>:101:test_call
```

### 5. Тест с двумя аудиофайлами

```powershell
.\.venv\Scripts\python.exe tools\send_rtp_wav.py --host 127.0.0.1 --port 5004 --codec slin16 --source-port 41000 --stream <path-to-first-audio-file.wav>:101:first_call --stream <path-to-second-audio-file.wav>:202:second_call
```

### 6. Поднять полный стенд через Asterisk

Этот режим нужен для проверки полного пути `Asterisk -> RTP -> ASR`.

```powershell
docker compose --profile asterisk up -d --build
```

Для демонстрационного прогона через `asterisk-runner`:

```powershell
docker compose --profile asterisk run --rm asterisk-runner
```

В тестовом Asterisk-контейнере используется встроенный синтетический аудиосигнал. Этот режим нужен для проверки транспортного контура, а не для оценки качества распознавания.

## Архитектура

Поток данных выглядит так:

`RTP sender -> UDP port -> RTP parser -> session key (ip:port:ssrc) -> per-session rolling buffer -> faster-whisper -> session files`

Основные части:

1. HTTP/API слой  
   На `FastAPI` подняты служебный API и простой сайт мониторинга сессий.

2. RTP listener  
   Сервис слушает один UDP-порт и принимает RTP-пакеты.

3. Разделение на сессии  
   Каждый поток определяется по тройке:
   - `source ip`
   - `source port`
   - `ssrc`

4. Буфер на каждую сессию  
   У каждой сессии свой `audio_buffer`, свои счётчики и свои файлы результата.

5. Псевдо-стриминг распознавания  
   Каждые `TRANSCRIBE_INTERVAL_SECONDS` сервис берёт последние `ROLLING_BUFFER_SECONDS` аудио и распознаёт их.

6. Файловый вывод  
   Для каждой сессии создаётся отдельная папка с текущим текстом, метаданными и историей обновлений.

## Основные переменные окружения

- `MODEL_SIZE` — размер модели `faster-whisper`
- `DEVICE` — `cpu`, `cuda` или `auto`
- `COMPUTE_TYPE` — обычно `int8` для CPU и `float16` для GPU
- `RTP_HOST` — адрес для RTP listener
- `RTP_PORT` — UDP-порт для RTP listener
- `UPSTREAM_CODEC` — кодек входящего RTP: `slin16` или `ulaw`
- `ROLLING_BUFFER_SECONDS` — размер rolling buffer одной сессии
- `TRANSCRIBE_INTERVAL_SECONDS` — как часто запускать распознавание
- `SESSION_IDLE_TIMEOUT_SECONDS` — через сколько секунд без RTP закрывать сессию
- `OUTPUT_DIR` — куда писать результат

## Как выглядит отправка RTP по UDP на сервер

На стороне АТС нужно настроить отправку медиапотока на сервер с сервисом.

Если сервис развёрнут на `123.123.123.123` и слушает `5004/udp`, то внешний RTP-поток должен уходить на:

- `host`: `123.123.123.123`
- `port`: `5004`
- `transport`: `udp`
- `encapsulation`: `rtp`
- `codec`: тот, который ждёт сервис, предпочтительно `slin16`

Если используется Asterisk с `ExternalMedia`, типовой запрос выглядит так:

```http
POST /ari/channels/externalMedia?app=voice-stream&external_host=123.123.123.123:5004&format=slin16&transport=udp&encapsulation=rtp&connection_type=client
```

Для другой АТС логика та же: она должна уметь отправить аудио звонка как `RTP over UDP` на IP и порт сервиса.

## Где лежит результат

По умолчанию результат пишется в:

```text
output/sessions/
```

Для каждой RTP-сессии создаётся отдельная папка. Пример:

```text
output/
  sessions/
    src-127_0_0_1-p41000-ssrc-101-t20260514T101010_123456Z/
      current_buffer.txt
      session_info.json
      buffer_updates.jsonl
```

Что внутри:
- `current_buffer.txt` — последнее распознанное содержимое rolling buffer по этой сессии
- `session_info.json` — служебная информация о сессии: `session_id`, `session_key`, `source`, `ssrc`, время старта и завершения
- `buffer_updates.jsonl` — история обновлений текста по сессии, которую использует веб-страница, чтобы не терять промежуточные куски

## Тесты

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Ограничения

- Это не настоящий streaming ASR.
- Модель одна, поэтому при нескольких сессиях распознавание идёт по очереди.
- На CPU задержка заметно растёт при увеличении числа звонков.
- Сервис не знает “человеческих” имён звонков, если они не передаются отдельно вне RTP.
