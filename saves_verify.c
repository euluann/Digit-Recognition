// encoding: utf-8
// Copyright (c) 2026 Luan Pestana
// SPDX-License-Identifier: MIT

#include "neuron.h"

#include <SDL2/SDL.h>
#include <SDL2/SDL_ttf.h>
#include <math.h>
#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <unistd.h>
#include <wchar.h>
#include <time.h>
#include <libgen.h>


// Detalhes do programa //
// 
#define WINDOW_TITLE "Saves Verify"
#define WINDOW_RESIZABLE true // Se true a janela ira se encaixar no tiling do window manager, se false sera uma janela flutuante

#define dir_limit 1024 // Limite de caracteres nos caminhos dos arquivos
#define FONT_PATH "data/fonts/InterVariable.ttf"
#define FONT_SIZE_SMALL 14
#define FONT_SIZE_MEDIUM 20
#define FONT_SIZE_LARGE 40

// Resolucao da janela, caso nao tenha WINDOW_RESIZABLE
int SCREEN_WIDTH = 800;
int SCREEN_HEIGHT = 600;

// Limite de FPS
double FPS_TARGET = 80.0;


// Cria um modelo de estrutura onde ficaram os ponteiros para os dados da janela, do renderizador, das fontes e das texturas
struct Program {
	SDL_Window *window;
	SDL_Renderer *renderer;
	TTF_Font *font_small;
	TTF_Font *font_medium;
	TTF_Font *font_large;
	SDL_Texture *fps_text_texture;
	char *program_dir;
};

// Cria um conjunto de opcoes para separar os desenhos de cada tela
enum Screen {
	MENU,
	GAME
};

// Inicializacao de funcoes criadas apos o main
bool sdl_initialize(struct Program *program);
bool load_media(struct Program *program);
void program_cleanup(struct Program *program, int exit_status);

// Funcao que eh chamada ao iniciar o programa
int main(){
	printf("Copyright (c) 2026 Luan Pestana\n");
	printf("https://github.com/euluann\n");
	printf("Using neuronlib %s\n\n", neuron_version());
	fflush(stdout);

	
	srand(time(NULL));

	int noise_range = 5;

	// Definindo estrutura da rede neural
	ForwardMemory forward_memory = {
		.model = malloc(4 * sizeof(int)),
		.model_length = 4,
		.ReLU_enabled = 1,
		.softmax_output_enabled = 1
	};
	forward_memory.model[0] = 784;
	forward_memory.model[1] = 64;
	forward_memory.model[2] = 32;
	forward_memory.model[3] = 10;
	// Inicializando sua memoria
	initialize_forward_memory(&forward_memory);

	// Cria uma estrutura chamada program com a modelo definido em Program, definindo window e rendere como NULL
	struct Program program = {
		.window = NULL,
		.renderer = NULL,
		.font_small = NULL,
		.font_medium = NULL,
		.font_large = NULL,
		.fps_text_texture = NULL,
		.program_dir = NULL
	};

	// Inicializa o SDL enviando o endereco da estrutura program, e se retornar true emite erro
	if (sdl_initialize(&program)){
		// Limpa, finaliza o SDL e fecha o programa com codigo de erro
		program_cleanup(&program, EXIT_FAILURE);
	}

	
	// Carrega os arquivos de midia enviando o endereco da estrutura program, e se retornar true emite erro
	if (load_media(&program)){
		// Limpa, finaliza o SDL e fecha o programa com codigo de erro
		program_cleanup(&program, EXIT_FAILURE);
	}

	// Caminhos temporarios
	char temp_path[dir_limit];

	// Poe em temp_path o endereco dos dados da rede neural e os carregam
	snprintf(temp_path, sizeof(temp_path), "%s/../data/training_data/network.data", program.program_dir);
	bool error = load(&forward_memory, temp_path);

	if (error == true){
		printf("Error loading network data: %s\n", temp_path);
		fflush(stdout);
	}


	// Obtem uma array que indica o estado de cada tecla com 0 ou 1, respectivamente solta ou pressionada
	const Uint8 *keys = SDL_GetKeyboardState(NULL);

	// Obtem o numero atual de um contador de alta precisao
	Uint64 past_timer = SDL_GetPerformanceCounter();

	// Variavel de SDL_Color que guarda a cor branca
	SDL_Color white_color = {255, 255, 255, 255};


	// Dados do texto do FPS
	// Retangulo onde ficara a textura do texto, somente X e Y podem ser alterados, W e H sao dependentes do tamanho do surface
	SDL_Rect fps_text_rect = {0, 0, 0, 0};

	// Inteiro onde ficara o numero do fps
	int fps = 0;

	// Texto do FPS que sera apresentado a tela
	char fps_text[20] = "";

	// Poe o inteiro fps em fps_text
	snprintf(fps_text, sizeof(fps_text), "FPS: %d", fps);
	
	// Gera um surface do texto
	SDL_Surface *fps_text_surface = TTF_RenderText_Blended(program.font_small, fps_text, white_color);
	// Poe a largura e altura do retangulo com a mesma altura e largura do surface
	fps_text_rect.w = fps_text_surface->w;
	fps_text_rect.h = fps_text_surface->w;
	// Gera uma textura do surface
	program.fps_text_texture = SDL_CreateTextureFromSurface(program.renderer, fps_text_surface);
	// Libera o surface
	SDL_FreeSurface(fps_text_surface);

	


	// Variavel que guarda o identificador da tela atual
	enum Screen current_screen = MENU;

	// Coordenadas do mouse na janela
	int mouse_x, mouse_y;
	SDL_Point mouse = {
		mouse_x, mouse_y
	};

	// Estado de cada botao do mouse
	bool mouse_left = false;
	bool mouse_right = false;

	
	// Botao de play
	SDL_Rect play_rect = {
		0, 0,
		400, 40
	};
	play_rect.x = SCREEN_WIDTH/2-play_rect.w/2;
	play_rect.y = SCREEN_HEIGHT/2-play_rect.h/2;


	// Quantidade de pixels no quadro
	int pixel_num = 28;
	// Tamanho do quadro, obtem metade da altura e arredonda para caber exatamente a quantidade de quadrados exigidos em pixel_num
	int picture_size = (int)(SCREEN_HEIGHT/2/pixel_num)*pixel_num;;

		// Tabuleiro com a intensidade de cada pixel do quadro
	double *pixel_intensity_board = calloc(pixel_num * pixel_num, sizeof(double));

	// Espessura do pincel
	double brush_thickness = 1;


	// Resposta da IA
	char response_text[12];


	// Rect e textura de todos os textos, exceto o texto do fps
	SDL_Rect all_text_rect = {0, 0, 0, 0};
	SDL_Texture *all_text_texture;
	SDL_Surface *all_text_surface;

	// Identificacao do numero atual no quadro para ler o arquivo de save
	int digit_to_read = 0;
	// Qual save sera lido de cada numero ao escolher o numero
	int *digits_saves_to_read = calloc(10, sizeof(int));

	// Quantidade de vezes que cada numero foi salvo
	int *digits_saves_quantity = calloc(10, sizeof(int));

	// Array de arrays onde ficara todos os saves lidos
	double ***digits_saves = malloc(10 * sizeof(double **));


	printf("<The first run usually takes longer>\n");
	printf("<Looking for saves...>\n");
	fflush(stdout); // Descarrega o buffer, atualiza o texto no terminal

	// Nome padrao do arquivos de save dos algarismos
	char digit_file_save[dir_limit];

	// Procura por saves
	// Percorre todos os algarismos
	for (int digit = 0; digit < 10; digit++){
		// Conta quantos arquivo de save existem e sao legiveis para o algarismo atual do loop
		while (1){
			snprintf(digit_file_save, dir_limit, "%s/../data/training_data/digit-%d_%d.bin", program.program_dir, digit, digits_saves_quantity[digit]);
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
		fflush(stdout);
	}

	memcpy(pixel_intensity_board, digits_saves[digit_to_read][digits_saves_to_read[digit_to_read]], forward_memory.model[0] * sizeof(double));

	while (true){
		// Obtem as coordenadas do mouse na janela
		Uint32 mouse_buttons = SDL_GetMouseState(&mouse_x, &mouse_y);
		mouse.x = mouse_x;
		mouse.y = mouse_y;
		
		
		// Obtem o numero atual de um contador de alta precisao
		Uint64 current_timer = SDL_GetPerformanceCounter();

		// Subtrai o numero atual do contador pelo numero do frame passado, e divide pela frequencia (numero que o contador acrescenta por segundo), obtendo o deltaTime
		double deltaTime = (double)(current_timer - past_timer) / SDL_GetPerformanceFrequency();

		// Atualiza o numero do contador do frame passado para o numero do contador do frame atual
		past_timer = current_timer;

		fps = 1/deltaTime;
		
		// Verificacao de eventos
		// Variavel que armazenara os eventos que o programa recebe
		SDL_Event event;
		// Procura eventos pendentes, se houver poe o evento no endereco de event e retorna 1, se nao houver retorna 0
		while (SDL_PollEvent(&event)) {
			// Verifica event.type e executa comandos em um caso especifico
			switch (event.type) {
			
			// Se igual a SDL_QUIT
			case SDL_QUIT:
				// Limpa e finaliza o programa
				program_cleanup(&program, EXIT_SUCCESS);
				// Para o switch
				break;

			// Se o evento foi relacionado a janela
			case SDL_WINDOWEVENT:
				// Variavel que especifica o evento que ocorreu relacionado a janela
				switch (event.window.event) {

				// Se a janela foi redimensionada
				case SDL_WINDOWEVENT_RESIZED:
					// Atualiza a variavel da altura e largura
					SCREEN_WIDTH = event.window.data1;
					SCREEN_HEIGHT = event.window.data2;

					play_rect.x = SCREEN_WIDTH/2-play_rect.w/2;
					play_rect.y = SCREEN_HEIGHT/2-play_rect.h/2;

					picture_size = (int)(SCREEN_HEIGHT/2/pixel_num)*pixel_num;
				}

			// Se o evento foi uma tecla sendo pressionada
			case SDL_KEYDOWN:
				// Variavel onde fica o codigo da tecla pressionada
				switch (event.key.keysym.scancode) {

				// Se a tecla pressionada foi Esc
				case SDL_SCANCODE_ESCAPE:
					// Limpa e finaliza o programa
					program_cleanup(&program, EXIT_SUCCESS);
					break;
				// Se a tecla pressionada foi Left_Control
				case SDL_SCANCODE_LCTRL:
					// Salva os pixels em um arquivo binario para treinamento com o numero identificado no nome //

					// Nome padrao do arquivo
					char file_name[] = "data/new_training_data/digit-0_000.bin";
					// Poe os valores como numero que o arquivo guarda e qual seu index (quantos existem do mesmo numero)
					sprintf(file_name, "data/new_training_data/digit-%d_%d.bin", digit_to_read, digits_saves_quantity[digit_to_read]);
					// Cria o arquivo, usando-o como write-byte
					FILE *file = fopen(file_name, "wb");

					// Verifica se foi possivel criar o arquivo
					if (file == NULL){
						break;
					}

					// Escreve os pixels do quadro no arquivo
					fwrite(pixel_intensity_board, sizeof(double), pixel_num*pixel_num, file);

					// Fecha o arquivo
					fclose(file);

					// Incrementa na quantidade de saves desse numero
					digits_saves_quantity[digit_to_read]++;
					break;

				// Verifica se a tecla pressionada foi alguma numerica, assim atualizando o numero que sera salvo para o numero da tecla pressionada
				case SDL_SCANCODE_0:
					digit_to_read = 0;
					goto load_digit;
					break;
				case SDL_SCANCODE_1:
					digit_to_read = 1;
					goto load_digit;
					break;
				case SDL_SCANCODE_2:
					digit_to_read = 2;
					goto load_digit;
					break;
				case SDL_SCANCODE_3:
					digit_to_read = 3;
					goto load_digit;
					break;
				case SDL_SCANCODE_4:
					digit_to_read = 4;
					goto load_digit;
					break;
				case SDL_SCANCODE_5:
					digit_to_read = 5;
					goto load_digit;
					break;
				case SDL_SCANCODE_6:
					digit_to_read = 6;
					goto load_digit;
					break;
				case SDL_SCANCODE_7:
					digit_to_read = 7;
					goto load_digit;
					break;
				case SDL_SCANCODE_8:
					digit_to_read = 8;
					goto load_digit;
					break;
				case SDL_SCANCODE_9:
					digit_to_read = 9;
					goto load_digit;
					break;

				default:
					break;
				}

				load_digit:
					memcpy(pixel_intensity_board, digits_saves[digit_to_read][digits_saves_to_read[digit_to_read]], forward_memory.model[0] * sizeof(double));

			// Se o botao direito ou esquerdo do mouse abaixou
			case SDL_MOUSEBUTTONDOWN:
				// Se mouse_X for false e o botao clicado for X, o define como true
				if (!mouse_left && event.button.button == SDL_BUTTON_LEFT){
					mouse_left = true;
				}

				if (!mouse_right && event.button.button == SDL_BUTTON_RIGHT){
					mouse_right = true;
				}


			// Se o botao direito ou esquerdo do mouse levantou
			case SDL_MOUSEBUTTONUP:
				
				if (mouse_left && event.button.button == SDL_BUTTON_LEFT){
					switch (current_screen) {
						
					// Se a tela atual for o MENU
					case MENU:
						// Se houve colisao do ponto onde esta o mouse com o botao de play
						if (SDL_PointInRect(&mouse, &play_rect)){
							// Muda de tela
							current_screen = GAME;
						}
					}

					mouse_left = false;
				}

				if (mouse_right && event.button.button == SDL_BUTTON_RIGHT){
					mouse_right = false;
				}
				
			// Se nao corresponde a nenhum caso
			default:
				break;
			}
		}
		
		// Limpar o renderizador
		SDL_RenderClear(program.renderer);

		
		// Obtem o tamanho de cada pixel do quadro
		int pixel_size = picture_size/pixel_num;
		// Rect reutilizado por cada pixel
		SDL_Rect paint_pixel = {(SCREEN_WIDTH-picture_size)/2, SCREEN_HEIGHT/4,pixel_size,pixel_size};

		if (keys[SDL_SCANCODE_SPACE]){
			// Gera um valor X e Y aleatorio para deslocar a imagem
			int rand_x = rand() % (noise_range*2+1) - noise_range;
			int rand_y = rand() % (noise_range*2+1) - noise_range;
			// Zera todos os pixels
			memset(pixel_intensity_board, 0, 784*sizeof(double));
			// Percorre toda a imagem do numero e aplica o movimento aleatorio
			for (int y = 0; y < 28; y++){
				for (int x = 0; x < 28; x++){
					int new_x = x+rand_x;
					int new_y = y+rand_y;
					if (new_x >= 0 && new_x < 28 && new_y >= 0 && new_y < 28){
						int index = new_x+new_y*28;
						pixel_intensity_board[index] = digits_saves[digit_to_read][digits_saves_to_read[digit_to_read]][x+y*28];
					}
				}
			}
		}

		// Ao pressionar W, avanca o numero do save que esta sendo lido
		if (keys[SDL_SCANCODE_W]){
			// Verifica se nao vai ultrapassar a quantidade de saves existentes
			if (digits_saves_to_read[digit_to_read] + 1 < digits_saves_quantity[digit_to_read]){
				digits_saves_to_read[digit_to_read]++;
				memcpy(pixel_intensity_board, digits_saves[digit_to_read][digits_saves_to_read[digit_to_read]], forward_memory.model[0] * sizeof(double));
			}
		}
		// Ao pressionar W, volta o numero do save que esta sendo lido
		if (keys[SDL_SCANCODE_S]){
			// Verifica se eh maior que zero
			if (digits_saves_to_read[digit_to_read] > 0){
				digits_saves_to_read[digit_to_read]--;
				memcpy(pixel_intensity_board, digits_saves[digit_to_read][digits_saves_to_read[digit_to_read]], forward_memory.model[0] * sizeof(double));
			}
		}
		
		// Desenha a borda do quadro
		SDL_Rect paint_border = {(SCREEN_WIDTH-picture_size)/2-2, SCREEN_HEIGHT/4-2,picture_size+4,picture_size+4};
		SDL_SetRenderDrawColor(program.renderer, 255, 255, 255, 255);
		SDL_RenderDrawRect(program.renderer, &paint_border);
		// Loop para desenhar o quadro
		for (int y = 0; y < pixel_num; y++){
			// Volta o x do pixel para o inicio horizontal do quadro
			paint_pixel.x = (SCREEN_WIDTH-picture_size)/2;
			for (int x = 0; x < pixel_num; x++){
				// Calcula a cor com a intensidade de cada pixel no tabuleiro
				Uint8 intensity = 255*pixel_intensity_board[y*pixel_num + x];
				SDL_SetRenderDrawColor(program.renderer, intensity, intensity, intensity, 255);
				// Desenha o pixel
				SDL_RenderFillRect(program.renderer, &paint_pixel);
				// Incrementa no X do pixel
				paint_pixel.x += pixel_size;
			}
			// Incrementa no Y do pixel
			paint_pixel.y += pixel_size;
		}

		// Obtem a resposta da IA
		double *response = NULL;
		response = forward(&forward_memory, pixel_intensity_board);

		// Obtem na resposta da IA o maior valor e seu index para saber qual numero a IA esta reconhecendo
		int digit_response = 0;
		double digit_response_value = 0;
		for (int i = 0; i < forward_memory.model[forward_memory.model_length-1]; i++){
			if (response[i] > digit_response_value){
				digit_response = i;
				digit_response_value = response[i];
			}
		}

		// Escrever na tela a resposta da IA //
		// Poe no response_text o numero que a IA reconheceu
		snprintf(response_text, sizeof(response_text), "Response: %d", digit_response);

		// Gera um surface do texto
		all_text_surface = TTF_RenderText_Blended(program.font_small, response_text, white_color);
		// Poe a largura e altura do retangulo com a mesma altura e largura do surface
		all_text_rect.w = all_text_surface->w;
		all_text_rect.h = all_text_surface->h;

		all_text_rect.x = SCREEN_WIDTH/2-all_text_rect.w/2;
		all_text_rect.y = SCREEN_HEIGHT/2-all_text_rect.h/2-picture_size/2-30;
		// Destroi a antiga textura
		SDL_DestroyTexture(all_text_texture);
		// Gera uma textura do surface
		all_text_texture = SDL_CreateTextureFromSurface(program.renderer, all_text_surface);
		// Libera o surface
		SDL_FreeSurface(all_text_surface);
		// Desenha o retangulo com a textura gerada com o texto
		SDL_RenderCopy(program.renderer, all_text_texture, NULL, &all_text_rect);


		// Quantas respostas mostrar
		int digit_show = 10;

		// Valor maximo na resposta da IA
		double max_digit_response_value = 1;
		// Resposta da IA
		digit_response = 0;
		digit_response_value = 0;

		// Escrever na tela a resposta da IA //
		for (int response_i = 0; response_i < digit_show; response_i++){

			// Zera o valor da resposta da IA 
			digit_response_value = 0;
			
			// Obtem na resposta da IA o maior valor e seu index para saber qual numero a IA esta reconhecendo
			for (int i = 0; i < forward_memory.model[forward_memory.model_length-1]; i++){
				// Se o numero de i tiver um valor maior doque o valor em digit_response_value e for menor doque o maximo
				if (response[i] > digit_response_value && response[i] < max_digit_response_value){
					// Atualiza o digit_response e digit_response_value para o valor maior
					digit_response = i;
					digit_response_value = response[i];
				}
			}

			// Atualiza o maximo, assim na proxima iteracao sera obtido o maior valor abaixo do valor desta iteracao
			max_digit_response_value = digit_response_value;

			// Poe no response_text o numero que a IA reconheceu
			snprintf(response_text, sizeof(response_text), "%d: %.2f%%", digit_response, digit_response_value*100);

			// Gera um surface do texto
			all_text_surface = TTF_RenderText_Blended(program.font_small, response_text, white_color);
			// Poe a largura e altura do retangulo com a mesma altura e largura do surface
			all_text_rect.w = all_text_surface->w;
			all_text_rect.h = all_text_surface->h;

			all_text_rect.x = SCREEN_WIDTH/2+picture_size/2+20;
			all_text_rect.y = SCREEN_HEIGHT/2-all_text_rect.h/2-picture_size/2+all_text_rect.h*response_i;
			// Destroi a antiga textura
			SDL_DestroyTexture(all_text_texture);
			// Gera uma textura do surface
			all_text_texture = SDL_CreateTextureFromSurface(program.renderer, all_text_surface);
			// Libera o surface
			SDL_FreeSurface(all_text_surface);
			// Desenha o retangulo com a textura gerada com o texto
			SDL_RenderCopy(program.renderer, all_text_texture, NULL, &all_text_rect);
		}


		// Gera um surface do texto
		all_text_surface = TTF_RenderText_Blended(program.font_small, (char *)"W and S to move up and down saves", white_color);
		// Poe a largura e altura do retangulo com a mesma altura e largura do surface
		all_text_rect.w = all_text_surface->w;
		all_text_rect.h = all_text_surface->h;

		all_text_rect.x = SCREEN_WIDTH/2-all_text_rect.w/2;
		all_text_rect.y = SCREEN_HEIGHT/2-all_text_rect.h/2+picture_size/2+20;
		// Destroi a antiga textura
		SDL_DestroyTexture(all_text_texture);
		// Gera uma textura do surface
		all_text_texture = SDL_CreateTextureFromSurface(program.renderer, all_text_surface);
		// Libera o surface
		SDL_FreeSurface(all_text_surface);
		// Desenha o retangulo com a textura gerada com o texto
		SDL_RenderCopy(program.renderer, all_text_texture, NULL, &all_text_rect);


		char text[] = "Reading save 00000 of digit 10";
		sprintf(text, "Reading save %d of digit %d", digits_saves_to_read[digit_to_read], digit_to_read);
		// Gera um surface do texto
		all_text_surface = TTF_RenderText_Blended(program.font_small, text, white_color);
		// Poe a largura e altura do retangulo com a mesma altura e largura do surface
		all_text_rect.w = all_text_surface->w;
		all_text_rect.h = all_text_surface->h;

		all_text_rect.x = SCREEN_WIDTH/2-all_text_rect.w/2;
		all_text_rect.y = SCREEN_HEIGHT/2-all_text_rect.h/2+picture_size/2+50;
		// Destroi a antiga textura
		SDL_DestroyTexture(all_text_texture);
		// Gera uma textura do surface
		all_text_texture = SDL_CreateTextureFromSurface(program.renderer, all_text_surface);
		// Libera o surface
		SDL_FreeSurface(all_text_surface);
		// Desenha o retangulo com a textura gerada com o texto
		SDL_RenderCopy(program.renderer, all_text_texture, NULL, &all_text_rect);


		// Gera um surface do texto
		all_text_surface = TTF_RenderText_Blended(program.font_small, (char *)"Press any digit to change the digit save", white_color);
		// Poe a largura e altura do retangulo com a mesma altura e largura do surface
		all_text_rect.w = all_text_surface->w;
		all_text_rect.h = all_text_surface->h;

		all_text_rect.x = SCREEN_WIDTH/2-all_text_rect.w/2;
		all_text_rect.y = SCREEN_HEIGHT/2-all_text_rect.h/2+picture_size/2+65;
		// Destroi a antiga textura
		SDL_DestroyTexture(all_text_texture);
		// Gera uma textura do surface
		all_text_texture = SDL_CreateTextureFromSurface(program.renderer, all_text_surface);
		// Libera o surface
		SDL_FreeSurface(all_text_surface);
		// Desenha o retangulo com a textura gerada com o texto
		SDL_RenderCopy(program.renderer, all_text_texture, NULL, &all_text_rect);



		

		// Atualiza a textura do texto do FPS	//
		
		// Poe o inteiro fps em fps_text
		snprintf(fps_text, sizeof(fps_text), "FPS: %d", fps);

		// Gera um surface do texto
		SDL_Surface *fps_text_surface = TTF_RenderText_Blended(program.font_small, fps_text, white_color);
		// Poe a largura e altura do retangulo com a mesma altura e largura do surface
		fps_text_rect.w = fps_text_surface->w;
		fps_text_rect.h = fps_text_surface->h;
		// Destroi a antiga textura
		SDL_DestroyTexture(program.fps_text_texture);
		// Gera uma textura do surface
		program.fps_text_texture = SDL_CreateTextureFromSurface(program.renderer, fps_text_surface);
		// Libera o surface
		SDL_FreeSurface(fps_text_surface);
		

		// Desenha o retangulo com a textura gerada com o texto do FPS
		SDL_RenderCopy(program.renderer, program.fps_text_texture, NULL, &fps_text_rect);

    // Define a cor como preto para preencher o fundo
		SDL_SetRenderDrawColor(program.renderer, 0, 0, 0, 255);
	
		// Apresenta o renderizador a tela
		SDL_RenderPresent(program.renderer);

		// Calcula quanto tempo levou este frame
		double elapsed = (double)(SDL_GetPerformanceCounter() - past_timer) / (double)SDL_GetPerformanceFrequency();
		// Calcula quantos segundos deve ter de delay para manter no fps alvo
		double delay = (1.0 / FPS_TARGET) - elapsed;
		// Apenas aplica o delay se for maior que zero
		if (delay > 0.0){
			// Converte para milisegundos de Uint32
			SDL_Delay((Uint32)(delay * 1000.0));
		}

	}

	// No fim do programa
	// Limpa e finaliza o SDL
	program_cleanup(&program, EXIT_SUCCESS);

	
	return 0;
}

// Limpa e finaliza o SDL
void program_cleanup(struct Program *program, int exit_status){
	// Destroi as texturas
	if (program->fps_text_texture){
		SDL_DestroyTexture(program->fps_text_texture);
	}
	
	// Fecha as 3 fontes abertas, destroi o renderizador e a janela presentes na estrutura em program, e finaliza o SDL e TTF
	TTF_CloseFont(program->font_small);
	TTF_CloseFont(program->font_medium);
	TTF_CloseFont(program->font_large);
	SDL_DestroyRenderer(program->renderer);
	SDL_DestroyWindow(program->window);
	TTF_Quit();
	SDL_Quit();
	exit(exit_status);
}

// Funcao para inicializar o SDL
bool sdl_initialize(struct Program *program){
	// Inicializa todos os subsistemas do SDL, printa e retorna true em caso de erro
	if (SDL_Init(SDL_INIT_EVERYTHING)){
		fprintf(stderr, "Error initializing SDL: %s\n", SDL_GetError());
		return true;
	}

	// Inicializa o SDL_ttf para desenhar textos, printa e retorna true em caso de erro
	if (TTF_Init()){
		fprintf(stderr, "Error Initializing SDL_ttf: %s\n", TTF_GetError());
	}

	// Define o window dentro da estrutura de program com o retorno de SDL_CreateWindow (retorna NULL ou um endereco)
	// Eh usado "->" pois program eh um ponteiro, entao "->" acessa window dentro da estrutura dentro do ponteiro que esta em program
	// Envia a flag de janela redimensionavel para o SDL_CreateWindow() se WINDOW_RESIZABLE for true
	if (WINDOW_RESIZABLE){
		program->window = SDL_CreateWindow(WINDOW_TITLE, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, SCREEN_WIDTH, SCREEN_HEIGHT, SDL_WINDOW_RESIZABLE);
	} else {
		program->window = SDL_CreateWindow(WINDOW_TITLE, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, SCREEN_WIDTH, SCREEN_HEIGHT, 0);
	}
	// Se retornar NULL printa o erro e retorna true
	if (!program->window){
		fprintf(stderr, "Error creating window: %s\n", SDL_GetError());
		return true;
	}

	// Define o renderer dentro da estrutura de program com o retorno de SDL_CreateRenderer() (retorna NULL ou um endereco)
	program->renderer = SDL_CreateRenderer(program->window, -1, SDL_RENDERER_ACCELERATED);
	// Se retornar NULL printa o erro e retorna true
	if (!program->window){
		fprintf(stderr, "Error creating window: %s\n", SDL_GetError());
		return true;
	}


	return false;
}

// Funcao para carregar arquivos de midia e obter o caminho da pasta onde se encontra o programa
bool load_media(struct Program *program){
	// Define os tres tamanhos de fontes dentro da estrutura de program com o retorno de TTG_OpenFont() (retorna NULL ou um endereço)
	// Se retornar NULL printa erro e retorna true

	// Variavel que guardara o endereco do programa
	char program_path[dir_limit];

	// Obtem o endereco do programa
	ssize_t result_len = readlink("/proc/self/exe", program_path, sizeof(program_path) - 1);

	// Verifica se a leitura foi possivel
	if (result_len == -1){
		perror("readlink");
		return true;
	}

	// Poe o terminador de string
	program_path[result_len] = '\0';
	// Obtem o endereco da pasta do programa e o armazena
	program->program_dir = strdup(dirname(program_path)); // dirname retorna um ponteiro dependente de program_path que deixa de existir ao finalizar esta funcao, porem strdup duplica a string, como malloc e strcpy juntos

	// Verifica se foi possivel duplicar s string
	if (program->program_dir == NULL){
		perror("strdup");
		return true;
	}

	// Obtem o endereco completo da fonte juntando o caminho da pasta do programa com o caminho da fonte (antes do caminho da fonte volta uma pasta devido a pasta bin onde os programas ficam)
	char real_font_path[dir_limit];
	snprintf(real_font_path, sizeof(real_font_path), "%s/../%s", program->program_dir, FONT_PATH);

	// Carrega a fonte para os tres tamanhos predefinidos

	program->font_small = TTF_OpenFont(real_font_path, FONT_SIZE_SMALL);
	if (!program->font_small){
		fprintf(stderr, "Error creating Font: %s\n", TTF_GetError());
		return true;
	}
	
	program->font_medium = TTF_OpenFont(real_font_path, FONT_SIZE_MEDIUM);
	if (!program->font_medium){
		fprintf(stderr, "Error creating Font: %s\n", TTF_GetError());
		return true;
	}
	
	program->font_large = TTF_OpenFont(real_font_path, FONT_SIZE_LARGE);
	if (!program->font_large){
		fprintf(stderr, "Error creating Font: %s\n", TTF_GetError());
		return true;
	}

	return false;
}