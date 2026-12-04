#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct HyMemoryTokenizerHandle HyMemoryTokenizerHandle;
typedef struct {
  uint8_t* data;
  size_t len;
  size_t capacity;
} HyMemoryBytes;
typedef struct {
  int32_t* data;
  size_t len;
  size_t capacity;
} HyMemoryIds;
HyMemoryTokenizerHandle* hymemory_tokenizer_open(const uint8_t*, size_t,
                                                 HyMemoryBytes*);
void hymemory_tokenizer_close(HyMemoryTokenizerHandle*);
void hymemory_bytes_free(HyMemoryBytes);
void hymemory_ids_free(HyMemoryIds);
int hymemory_tokenizer_encode(const HyMemoryTokenizerHandle*, const uint8_t*,
                              size_t, int, HyMemoryIds*, HyMemoryBytes*);
int hymemory_tokenizer_decode(const HyMemoryTokenizerHandle*, const int32_t*,
                              size_t, int, HyMemoryBytes*, HyMemoryBytes*);
uint32_t hymemory_tokenizer_vocab_size(const HyMemoryTokenizerHandle*);
int32_t hymemory_tokenizer_token_id(const HyMemoryTokenizerHandle*,
                                    const uint8_t*, size_t);
int hymemory_tokenizer_is_stop(const HyMemoryTokenizerHandle*, int32_t);
int hymemory_tokenizer_piece(const HyMemoryTokenizerHandle*, uint32_t,
                             HyMemoryBytes*, HyMemoryBytes*);
int hymemory_tokenizer_render(const HyMemoryTokenizerHandle*, const uint8_t*,
                              size_t, HyMemoryBytes*, HyMemoryBytes*);
#ifdef __cplusplus
}
#endif
