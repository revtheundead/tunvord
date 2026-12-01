# JSON for the template's inputs (messages, tools and the other request values).
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(nlohmann_json)

tunvord_add_library(chat)
target_link_libraries(tunvord_chat PUBLIC nlohmann_json::nlohmann_json)
