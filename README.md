In which I fend off the occasional bout of boredom by tinkering with game programming stuff.

## Current state (engine)

- Scheduler: done
- ECS: done
- Asset server: rudimentary but useable, will need a lot more iteration
- Renderer: Some initial scaffolding in place

## Current state (game)

Nothing to speak of.

## Dependencies

Install deps (SDL3 and wgpu-native) to `./vendor`.

Required structure:
```
vendor/
├── include/
│   ├── SDL3/                  # SDL3 headers (SDL.h, SDL_metal.h, ...)
│   └── webgpu/                # wgpu-native headers (webgpu.h, wgpu.h)
└── lib/
    ├── libSDL3.dylib
    └── libwgpu_native.dylib
```

## Build and run

Run the engine's unit tests, from `arda-engine/`:
```sh
zig build test -Dinclude=../vendor/include -Dlib=../vendor/lib
```

Build and run the game, from `arda/`:
```sh
zig build run -Dinclude=../vendor/include -Dlib=../vendor/lib
```
