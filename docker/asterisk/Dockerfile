FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends asterisk ca-certificates curl sox \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /var/lib/asterisk/sounds/custom \
    && mkdir -p /var/lib/asterisk/sounds/en/custom \
    && mkdir -p /var/lib/asterisk/sounds/en

COPY docker/asterisk/config/http.conf /etc/asterisk/http.conf
COPY docker/asterisk/config/ari.conf /etc/asterisk/ari.conf
COPY docker/asterisk/config/extensions.conf /etc/asterisk/extensions.conf

RUN sox -n -r 16000 -c 1 -b 16 /tmp/test.wav synth 10 sine 440 sine 660 mix vol 0.2 \
    && sox /tmp/test.wav -r 8000 -c 1 -t ul /var/lib/asterisk/sounds/test.ulaw \
    && sox /tmp/test.wav -r 8000 -c 1 -t ul /var/lib/asterisk/sounds/custom/test.ulaw \
    && sox /tmp/test.wav -r 8000 -c 1 -t ul /var/lib/asterisk/sounds/en/custom/test.ulaw \
    && sox /tmp/test.wav -r 8000 -c 1 -t ul /var/lib/asterisk/sounds/en/test.ulaw \
    && sox /tmp/test.wav -r 8000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/test.sln \
    && sox /tmp/test.wav -r 8000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/custom/test.sln \
    && sox /tmp/test.wav -r 8000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/en/custom/test.sln \
    && sox /tmp/test.wav -r 8000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/en/test.sln \
    && sox /tmp/test.wav -r 16000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/test.sln16 \
    && sox /tmp/test.wav -r 16000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/custom/test.sln16 \
    && sox /tmp/test.wav -r 16000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/en/custom/test.sln16 \
    && sox /tmp/test.wav -r 16000 -c 1 -e signed-integer -b 16 -t raw /var/lib/asterisk/sounds/en/test.sln16 \
    && rm -f /tmp/test.wav

EXPOSE 8088

CMD ["asterisk", "-f", "-vvv"]
