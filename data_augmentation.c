// encoding: utf-8
// Copyright (c) 2026 Luan Pestana
// SPDX-License-Identifier: MIT

#define dir_limit 1024

#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <string.h>
#include <libgen.h>

// Funcao principal
int main(){
	printf("Copyright (c) 2026 Luan Pestana\n");
	printf("https://github.com/euluann\n");
	fflush(stdout);

	
	srand(time(NULL));

	int translation_range = 4; // Quantos pixels a imagens pode variar para cada lado
	int resolution = 28; // Resolucao da imagem quadrada


	


	// Obtem o caminho do programa
	char program_path[dir_limit];
	ssize_t result_len = readlink("/proc/self/exe", program_path, sizeof(program_path));

	// Verifica se a leitura foi possivel
	if (result_len == -1){
		perror("readlink");
		exit(EXIT_FAILURE);
	}

	// Poe um terminador de string no final do caminho do programa
	program_path[result_len] = '\0';
	// Obtem o caminho da pasta do programa
	char *program_dir = dirname(program_path);
	// Caminhos temporarios
	char temp_path[dir_limit];


	// Quantidade de pixels nos numeros
	int digits_lenght = resolution*resolution;
	
	// Quantidade de vezes que cada algarismo foi salvo
	int *digits_saves_quantity = calloc(10, sizeof(int));

	// Array de arrays onde ficara todos os saves lidos
	double ***digits_saves = malloc(10 * sizeof(double **));

	// Array de respostas desejadas para cada numero
	double **desired = malloc(10 * sizeof(double *));

	// Conta quantos saves tem de cada algarismo //
	printf("<Looking for saves...>\n");
	// Nome padrao do arquivos de save dos algarismos
	char digit_file_save[dir_limit];
	// Percorre todos os algarismos
	for (int digit = 0; digit < 10; digit++){
		// Aloca memoria e define a resposta desejavel para cada numero, exemplo para o numero 4: {0,0,0,0,1,0,0,0,0,0}
		desired[digit] = calloc(10, sizeof(double));
		desired[digit][digit] = 1;

		// Conta quantos arquivo de save existem e sao legiveis para o algarismo atual do loop
		while (1){
			snprintf(digit_file_save, dir_limit, "%s/../data/training_data/digit-%d_%d.bin", program_dir, digit, digits_saves_quantity[digit]);
			// Verifica se o arquivo de save existe e eh legivel
			if (access(digit_file_save, F_OK | R_OK) == 0){
				// Incrementa na quantidade de saves desse algarismo
				digits_saves_quantity[digit]++;

				// Verifica se eh o primeiro save deste algarismo
				if (digits_saves_quantity[digit] == 1){
					// Aloca memoria pro endereco do primeiro endereco de save
					digits_saves[digit] = malloc(1 * sizeof(double *));
				} else {
					// Realoca mais endereco para os novos enderecos de saves
					digits_saves[digit] = realloc(digits_saves[digit], digits_saves_quantity[digit] * sizeof(double *));
				}

				// Aloca memoria para todos os valores do save
				digits_saves[digit][digits_saves_quantity[digit]-1] = malloc(digits_lenght * sizeof(double));

				// Abre o arquivo de save
				FILE *file = fopen(digit_file_save, "rb");
				// Le o arquivo de save
				size_t read = fread(digits_saves[digit][digits_saves_quantity[digit]-1], sizeof(double), digits_lenght, file);
				// Verifica se a leitura foi completa
				if (read != digits_lenght){
					printf("<Save %d of digit %d is corrupted>\n", digits_saves_quantity[digit], digit);
				}

				fclose(file);
				

			} else {
				// Quebra o loop
				break;
			}
		}
	}

	for (int digit = 0; digit < 10; digit++){
		printf("Digit %d with %d saves\n", digit, digits_saves_quantity[digit]);
	}

	printf("<Translation Started>\n");

	// Memoria para armazenar temporariamente cada numero apos sofrer a translacao
	double *translated_digit = malloc(digits_lenght * sizeof(double));

	// Percorre todos os algarismos
	for (int digit = 0; digit < 10; digit++){

		// Percorre todos os saves
		int save_quantity = digits_saves_quantity[digit];
		for (int save_i = 0; save_i < save_quantity; save_i++){
			// Zera todos os pixels da memoria do numero modificado
			memset(translated_digit, 0, digits_lenght * sizeof(double));

			// Gera translacoes aleatorias para X e Y de todos os pixels do numero
			int rand_x = (rand() % translation_range + 1) * (rand() % 2 == 0 ? 1 : -1);
			int rand_y = (rand() % translation_range + 1) * (rand() % 2 == 0 ? 1 : -1);
			// Coordenadas novas dos pixels
			int new_x = 0;
			int new_y = 0;
			for (int y = 0; y < resolution; y++){
				for (int x = 0; x < resolution; x++){
					new_x = x+rand_x;
					new_y = y+rand_y;
					// Se estiver dentro do quadro
					if (new_x >= 0 && new_x < 28 && new_y >= 0 && new_y < 28){
						// Aplica a deslocacao no pixel e salva em trasnlated_digit
						translated_digit[new_x+new_y*28] = digits_saves[digit][save_i][x+y*28];
					}
				}
			}
			// Salva os numeros modificados em um arquivo binario para treinamento com o numero identificado no nome //

			// Nome padrao do arquivo
			char file_name[dir_limit];
			// Poe os valores como numero que o arquivo guarda e qual seu index (quantos existem do mesmo numero)
			snprintf(file_name, dir_limit, "%s/../data/new_training_data/digit-%d_%d.bin", program_dir, digit, save_quantity+save_i);
			// Cria o arquivo, usando-o como write-byte
			FILE *file = fopen(file_name, "wb");

			// Verifica se foi possivel criar o arquivo
			if (file == NULL){
				break;
			}

			// Escreve os pixels do quadro no arquivo
			fwrite(translated_digit, sizeof(double), digits_lenght, file);

			// Fecha o arquivo
			fclose(file);

		}
	}

	printf("<Translation Complete>\n");

	printf("Translated digits saved in data/new_training_data\n");

	return 0;
}
