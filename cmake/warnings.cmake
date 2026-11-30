# Warning flags for every tunvord target. TUNVORD_WERROR turns them into errors, as CI does.
function(tunvord_apply_warnings target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
                                           -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual)
  if(TUNVORD_WERROR)
    target_compile_options(${target} PRIVATE -Werror)
  endif()
endfunction()
