tunvord_add_library(intervene DEPENDS model gguf)
target_link_libraries(tunvord_intervene PUBLIC nlohmann_json::nlohmann_json)
