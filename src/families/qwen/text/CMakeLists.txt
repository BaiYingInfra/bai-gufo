# Qwen tokenizer and chat template (CPU). Flash-Next, Qwen-Image-2.1 and the
# Qwen 27B model all bind these; openai_chat_test binds the chat template too.
add_library(bainova_qwen_text STATIC
  tokenizer.cpp
  chat_template.cpp)
target_include_directories(bainova_qwen_text PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(bainova_qwen_text PUBLIC
  bainova_core
  bainova_qwen_config
  bainova_qwen_control_tokens)
