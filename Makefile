CC = gcc
CFLAGS = -O3 -march=native -fopenmp
SDL_CFLAGS = $(shell pkg-config --cflags sdl2)
SDL_LIBS = $(shell pkg-config --libs sdl2)

.PHONY: all font record live galaxy4k clean

all: demo galaxy

font.bin: genfont.py
	python3 genfont.py

font:
	python3 genfont.py

demo: demo.c font.bin
	$(CC) $(CFLAGS) demo.c -o demo $(SDL_CFLAGS) $(SDL_LIBS) -lm

galaxy: galaxy.c
	$(CC) $(CFLAGS) galaxy.c -o galaxy -lm

live: demo
	./demo live

record: demo
	mkdir -p out
	./demo record out/avdivo-demo.mp4

galaxy4k: galaxy
	mkdir -p out
	./galaxy 3840 2160 out/galaxy-4k.ppm
	ffmpeg -y -loglevel error -i out/galaxy-4k.ppm out/galaxy-4k.png
	rm -f out/galaxy-4k.ppm

clean:
	rm -f demo galaxy
