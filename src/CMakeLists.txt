add_fcitx5_addon(dll dll.cpp)
target_link_libraries(dll Fcitx5::Core Fcitx5::Config DllCore)
set_target_properties(dll PROPERTIES PREFIX "")
install(TARGETS dll DESTINATION "${CMAKE_INSTALL_LIBDIR}/fcitx5")

fcitx5_translate_desktop_file(dll.conf.in dll.conf)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/dll.conf"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/fcitx5/inputmethod")

configure_file(dll-addon.conf.in.in dll-addon.conf.in)
fcitx5_translate_desktop_file("${CMAKE_CURRENT_BINARY_DIR}/dll-addon.conf.in" dll-addon.conf)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/dll-addon.conf" RENAME dll.conf
        DESTINATION "${FCITX_INSTALL_PKGDATADIR}/addon")

configure_file(dictionary_list.in dictionary_list @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/dictionary_list"
        DESTINATION "${FCITX_INSTALL_PKGDATADIR}/dll")
