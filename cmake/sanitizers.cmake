# Sanitizers from TUNVORD_SANITIZE, applied to every target. ASan with UBSan on every change;
# TSan on its own build, since it can't be combined with ASan.
if(TUNVORD_SANITIZE)
  list(JOIN TUNVORD_SANITIZE "," _tunvord_sanitizers)
  add_compile_options(-fsanitize=${_tunvord_sanitizers} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${_tunvord_sanitizers})
endif()
