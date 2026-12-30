CC ?= cc
CFLAGS ?= -O2
BUILD_DIR ?= build

STRICT_CFLAGS = -std=c11 -Wall -Wextra -Werror
LIBRARY = $(BUILD_DIR)/libsoftverbs.so
SMOKE = $(BUILD_DIR)/discovery_smoke
MEMORY_SMOKE = $(BUILD_DIR)/memory_smoke
QUEUE_SMOKE = $(BUILD_DIR)/queue_smoke
WRITE_SMOKE = $(BUILD_DIR)/write_smoke
SEND_SMOKE = $(BUILD_DIR)/send_smoke

.PHONY: all demo check check-sanitized
all: $(LIBRARY) $(SMOKE) $(MEMORY_SMOKE) $(QUEUE_SMOKE) $(WRITE_SMOKE) $(SEND_SMOKE)

$(BUILD_DIR):
	mkdir -p "$@"

$(LIBRARY): softverbs.c softverbs.lds Makefile | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) -pthread -fPIC -shared \
		$(LDFLAGS) -Wl,-z,defs,--version-script=softverbs.lds -o "$@" softverbs.c

$(SMOKE): discovery_smoke.c Makefile | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $(LDFLAGS) \
		-o "$@" discovery_smoke.c -libverbs

$(MEMORY_SMOKE): memory_smoke.c Makefile | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $(LDFLAGS) \
		-o "$@" memory_smoke.c -libverbs

$(QUEUE_SMOKE): queue_smoke.c Makefile | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $(LDFLAGS) \
		-o "$@" queue_smoke.c -libverbs

$(WRITE_SMOKE): write_smoke.c Makefile | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $(LDFLAGS) \
		-o "$@" write_smoke.c -libverbs

$(SEND_SMOKE): send_smoke.c Makefile | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(STRICT_CFLAGS) $(LDFLAGS) \
		-o "$@" send_smoke.c -libverbs

demo: $(LIBRARY) $(SEND_SMOKE)
	sh check-discovery.sh --demo "$(abspath $(SEND_SMOKE))" "$(abspath $(LIBRARY))" "$(ASAN_RUNTIME)"

check: all
	sh check-discovery.sh "$(abspath $(SMOKE))" "$(abspath $(LIBRARY))" \
		"$(ASAN_RUNTIME)" "$(abspath $(MEMORY_SMOKE))" "$(abspath $(QUEUE_SMOKE))" \
		"$(abspath $(WRITE_SMOKE))" "$(abspath $(SEND_SMOKE))"

check-sanitized:
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
	$(MAKE) BUILD_DIR="$(BUILD_DIR)/asan-ubsan" \
		CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" \
		ASAN_RUNTIME="$$($(CC) -print-file-name=libasan.so)" check
