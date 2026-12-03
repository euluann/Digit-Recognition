// encoding: utf-8
// Copyright (c) 2026 Luan Pestana
// SPDX-License-Identifier: MIT

#define dir_limit 1024 // Limite de caracteres nos caminhos dos arquivos

#include "neuron.h"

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
	printf("Using neuronlib %s\n\n", neuron_version());
	fflush(stdout);

	srand(time(NULL));

	int max_epochs = 1; // Quantidade de repeticoes do treinamento
	bool new_ia = false; // Cria pesos aleatorios ao inves de carregar pesos armazenados

	// Definindo estrutura da rede neural
	ForwardMemory forward_memory = {
		.model = malloc(4 * sizeof(int)),
		.model_length = 4,
		.ReLU_enabled = 1,
		.softmax_output_enabled = 1,
		.learning_rate = 1
	};
	forward_memory.model[0] = 784;
	forward_memory.model[1] = 64;
	forward_memory.model[2] = 32;
	forward_memory.model[3] = 10;
	// Inicializando sua memoria
	initialize_forward_memory(&forward_memory);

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

	// Se nao for uma IA nova
	if (!new_ia){
		// Obtem o caminho completo dos dados da IA
		snprintf(temp_path, dir_limit, "%s/../data/training_data/network.data", program_dir);
		// Carrega os pesos anteriores
		bool result = load(&forward_memory, temp_path);

		// Verifica se foi possivel carregar
		if (result == true){
			printf("Error loading network data: %s\n", temp_path);
			exit(EXIT_FAILURE);
		}
	}

	// Quantidade de vezes que cada algarismo foi salvo
	int *digits_saves_quantity = calloc(10, sizeof(int));
	int total_digits_saves = 0;

	// Array de arrays onde ficara todos os saves lidos
	double ***digits_saves = malloc(10 * sizeof(double **));

	// Array de respostas desejadas para cada numero
	double **desired = malloc(10 * sizeof(double *));

	printf("<The first run usually takes longer>\n");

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
				total_digits_saves++;

				// Verifica se eh o primeiro save deste algarismo
				if (digits_saves_quantity[digit] == 1){
					// Aloca memoria pro endereco do primeiro endereco de save
					digits_saves[digit] = malloc(1 * sizeof(double *));
				} else {
					// Realoca mais endereco para os novos enderecos de saves
					digits_saves[digit] = realloc(digits_saves[digit], digits_saves_quantity[digit] * sizeof(double *));
				}

				// Aloca memoria para todos os valores do save
				digits_saves[digit][digits_saves_quantity[digit]-1] = malloc(forward_memory.model[0] * sizeof(double));

				// Abre o arquivo de save
				FILE *file = fopen(digit_file_save, "rb");
				// Le o arquivo de save
				size_t read = fread(digits_saves[digit][digits_saves_quantity[digit]-1], sizeof(double), forward_memory.model[0], file);
				// Verifica se a leitura foi completa
				if (read != forward_memory.model[0]){
					printf("<Save %d of digit %d is corrupted>\n", digits_saves_quantity[digit], digit);
				}

				fclose(file);
				

			} else {
				// Quebra o loop
				break;
			}
		}
		printf("Digit %d with %d saves\n", digit, digits_saves_quantity[digit]);
	}

	if (total_digits_saves == 0){
		printf("<No save found>\n");
		exit(0);
	}

	printf("<Training Started>\n");

	// Loss no comeco do treinamento
	double before_loss = 0;
	// Loss no fim do treinamento
	double after_loss = 0;

	// Quantidade de loss somadas, para tirar a media
	int before_num = 0;
	int after_num = 0;

	int percent_complete = 0; // Porcentagem completa
	int iterations_num = 0; // Conta as iteracoes para saber a porcentagem q foi completa

	// Estrutura onde ficara o tamanho do terminal
	struct winsize ws;

	time_t time_save = time(NULL); // Salva o tempo no comeco do treinamento para saber o tempo decorrido ao fim do treinamento

	printf("\n0%% Complete");
	fflush(stdout); // Forca a atualizacao do terminal, sem esperar pelo buffer
	// Percorre todas as epocas, com uma extra
	for (int epoch = 0; epoch < max_epochs+1; epoch++){
		// Percorre todos os algarismos
		for (int digit = 0; digit < 10; digit++){
			// Percorre todos os saves
			int save_quantity = digits_saves_quantity[digit];
			for (int save_i = 0; save_i < save_quantity; save_i++){
				iterations_num++; // Aumenta a quantidade de iteracoes ja contadas

				// Se for a primeira epoca
				if (epoch == 0){
					// Obtem a loss e soma ao total
					double *response = forward(&forward_memory, digits_saves[digit][save_i]);
					before_loss += compute_loss(&forward_memory, response, desired[digit]);
					before_num++;
				}


				
				// Se nao for a ultima epoca
				if (epoch < max_epochs){
					// Aplica o backward para o treinamento
					backward(&forward_memory, desired[digit], digits_saves[digit][save_i]);
				}

				// Calcula a porcentagem atual
				int new_percent_complete = (double)iterations_num/(double)(total_digits_saves*(max_epochs+1))*100;

				// Atualiza o texto na tela e a barra de progresso se a porcentagem mudar
				if (new_percent_complete > percent_complete){
					percent_complete = new_percent_complete;
					printf("\r\033[2K%d%% Complete", percent_complete); // "\r" volta ao inicio da linha, "\033[2K" limpa a linha onde o cursor esta
					printf("  [");

					ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws);


					// Quantos caracteres preenchidos na barra de progresso
					int progress_bar = ws.ws_col/2*percent_complete/100;

					// Escreve a barra de progresso
					for (int i = 0; i < ws.ws_col/2; i++){
						if (i <= progress_bar){
							printf("\033[34m#\033[0m");
						} else {
							printf("-");
						}
					}
					
					printf("]");

					fflush(stdout); // Forca a atualizacao do terminal, sem esperar pelo buffer
				}
				

				// Se for a ultima epoca (a extra)
				if (epoch == max_epochs){
					// Obtem a loss e soma ao total
					double *response = forward(&forward_memory, digits_saves[digit][save_i]);
					after_loss += compute_loss(&forward_memory, response, desired[digit]);
					after_num++;
				}
			}
		}
		apply_gradients(&forward_memory);
	}

	// Tira a media das loss somadas
	before_loss /= before_num;
	after_loss /= after_num;


	printf("\n\nTraining time: %ds\n", time(NULL)-time_save);
	printf("Before loss: %f\n", before_loss);
	printf("After loss: %f\n", after_loss);
	printf("Difference: %f\n", after_loss-before_loss);

	printf("<Training Completed>\n");

	// Se o treinamento aumentou a loss
	if (after_loss-before_loss > 0){
		// Pergunta ao usuario se deseja salvar

		printf("The training increased the loss, save changes? (y/N) ");
		char response;
		scanf("%c", &response);
		if (response == 'Y' || response == 'y'){
			snprintf(temp_path, dir_limit, "%s/../data/training_data/network.data", program_dir);
			// Salva os pesos
			save(&forward_memory, temp_path);
		}
	} else { // Se o treinamento diminuiu a loss
		snprintf(temp_path, dir_limit, "%s/../data/training_data/network.data", program_dir);
		// Salva os pesos
		save(&forward_memory, temp_path);
	}

	return 0;
}
