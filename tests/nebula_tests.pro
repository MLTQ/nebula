QT += core gui network qml quick quickcontrols2 opengl dbus testlib
CONFIG += c++17 testcase
TARGET = nebula_tests
TEMPLATE = app

CUDA_DIR = /opt/cuda
INCLUDEPATH += ../src $$CUDA_DIR/include
LIBS += -L$$CUDA_DIR/lib64 -lcudart -lcublasLt -lsqlite3 -Wl,-rpath,$$CUDA_DIR/lib64

HEADERS += \
    ../src/backend.h \
    ../src/bpe_tokenizer.h \
    ../src/clipstral_cuda.h \
    ../src/filepicker.h \
    ../src/indexer.h \
    ../src/labeler.h \
    ../src/media_store.h \
    ../src/nebula_viewport.h \
    ../src/organizer.h \
    ../src/portalfilepicker.h \
    ../src/theme.h \
    ../src/translator.h \
    ../src/umap_cuda.h

SOURCES += \
    nebula_tests.cpp \
    ../src/backend.cpp \
    ../src/bpe_tokenizer.cpp \
    ../src/indexer.cpp \
    ../src/labeler.cpp \
    ../src/media_store.cpp \
    ../src/nebula_viewport.cpp \
    ../src/organizer.cpp \
    ../src/portalfilepicker.cpp \
    ../src/theme.cpp \
    ../src/translator.cpp

CUDA_SOURCES += \
    ../src/clipstral_kernels.cu \
    ../src/umap_cuda.cu

cuda.input = CUDA_SOURCES
cuda.output = ${QMAKE_FILE_BASE}_cuda.o
cuda.commands = $$CUDA_DIR/bin/nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_89,code=sm_89 -Xcompiler -fPIC -I$$PWD/../src -c ${QMAKE_FILE_NAME} -o ${QMAKE_FILE_OUT}
cuda.variable_out = OBJECTS
cuda.clean = ${QMAKE_FILE_BASE}_cuda.o
QMAKE_EXTRA_COMPILERS += cuda
