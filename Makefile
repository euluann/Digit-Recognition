# Variaveis
CC = gcc
CFLAGS = -O3 -Iinclude/

LDFLAGS = 
LDLIBS = -lm

SDL_CFLAGS := $(shell pkg-config --cflags sdl2 SDL2_ttf)
SDL_LIBS := $(shell pkg-config --libs sdl2 SDL2_ttf)

LIB_SOURCES := $(wildcard src/*.c)


# Declaracoes
all: main train data_augmentation saves_verify end

main: bin/main

train: bin/train

data_augmentation: bin/data_augmentation

saves_verify: bin/saves_verify


# Dependencias
bin:
	mkdir -p bin

# Compilacoes
bin/main: main.c $(LIB_SOURCES) | bin
	$(CC) $(CFLAGS) $(SDL_CFLAGS) $(LDFLAGS) $(SDL_LIBS) $(LDLIBS) $^ -o $@

bin/train: train.c $(LIB_SOURCES) | bin
	$(CC) $(CFLAGS) $(LDFLAGS) $(LDLIBS) $^ -o $@

bin/data_augmentation: data_augmentation.c | bin
	$(CC) $(CFLAGS) $(LDFLAGS) $(LDLIBS) $< -o $@

bin/saves_verify: saves_verify.c $(LIB_SOURCES) | bin
	$(CC) $(CFLAGS) $(SDL_CFLAGS) $(LDFLAGS) $(SDL_LIBS) $(LDLIBS) $^ -o $@

# Fim
end:
	@echo
	@echo "Build completed successfully!"
	@echo "Executables are located in bin/"

# Limpar
clean:
	rm -rf bin/

# Nao arquivos
.PHONY: all clean main train data_augmentation saves_verify
