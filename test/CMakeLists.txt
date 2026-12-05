configure_file(testdir.h.in ${CMAKE_CURRENT_BINARY_DIR}/testdir.h @ONLY)
configure_file(data/dictionary_list.in ${CMAKE_CURRENT_BINARY_DIR}/dll/dictionary_list @ONLY)

# Minimal fcitx data layout: addon, input method, dictionary list, a tiny
# dictionary and a tiny base model.
add_custom_target(copy-test-data
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/addon
    COMMAND ${CMAKE_COMMAND} -E copy ${PROJECT_BINARY_DIR}/src/dll-addon.conf ${CMAKE_CURRENT_BINARY_DIR}/addon/dll.conf
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/inputmethod
    COMMAND ${CMAKE_COMMAND} -E copy ${PROJECT_BINARY_DIR}/src/dll.conf ${CMAKE_CURRENT_BINARY_DIR}/inputmethod/dll.conf
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/dll
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/data/test.dict ${CMAKE_CURRENT_BINARY_DIR}/dll/test.dict
    COMMAND ${DLL_TRAIN_BIN} --min-count 1 -o ${CMAKE_CURRENT_BINARY_DIR}/dll/base.ngram ${CMAKE_CURRENT_SOURCE_DIR}/data/corpus.txt
    )
add_dependencies(copy-test-data dll-addon.conf.in-fmt dll.conf.in-fmt dll-core)

include_directories(${CMAKE_CURRENT_BINARY_DIR})
add_executable(testdll testdll.cpp)
target_link_libraries(testdll Fcitx5::Core Fcitx5::Module::TestFrontend)
add_dependencies(testdll dll copy-test-data)
add_test(NAME testdll COMMAND testdll)
