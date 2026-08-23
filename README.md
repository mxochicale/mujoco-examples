# Mujoco examples

## Clone repo
```bash
git clone git@github.com:mxochicale/mujoco-examples.git
```

## References
* https://github.com/mxochicale/mujoco-examples/discussions
* https://mujoco.org/
* https://mujoco.readthedocs.io/en/stable/programming/index.html#building-from-source
* https://github.com/google-deepmind/mujoco/tree/main/model


## Building from source in local Ubuntu machine
```bash
cd ~/repositories
git clone https://github.com/google-deepmind/mujoco.git
cd mujoco
mkdir -p build && cd build
cmake ..
cmake --build .
```

## Run examples

* Watch MuJoCo simulate tutorial: https://www.youtube.com/watch?v=P83tKA1iz2Y&t=22s

```bash
cd $HOME/repositories/mujoco/build/bin
./simulate ../model/humanoid.xml
./simulate ../model/22_humanoids.xml 
./simulate ../model/humanoid100.xml
```


## MuJoCo MPC (MJPC) 
```bash
git clone https://github.com/google-deepmind/mujoco_mpc
sudo apt-get update && sudo apt-get install cmake libgl1-mesa-dev libxinerama-dev libxcursor-dev libxrandr-dev libxi-dev ninja-build zlib1g-dev clang-12
cd mujoco_mpc
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE:STRING=Release -G Ninja -DCMAKE_C_COMPILER:STRING=gcc -DCMAKE_CXX_COMPILER:STRING=g++ -DMJPC_BUILD_GRPC_SERVICE:BOOL=ON -DCMAKE_SKIP_INSTALL_RULES=ON
#cmake .. -DCMAKE_BUILD_TYPE:STRING=Release -G Ninja -DCMAKE_C_COMPILER:STRING=clang-12 -DCMAKE_CXX_COMPILER:STRING=clang++-12 -DMJPC_BUILD_GRPC_SERVICE:BOOL=ON
cmake --build . --config=Release
#Run GUI application
cd bin
./mjpc
```

## Build using Docker

Remember to run the `xhost +` command which allows X11 forwarding from the host machine, granting the necessary permissions for Docker containers to display graphical outputs [:link:](https://github.com/RainbowRobotics/rby1-sdk/discussions/44#discussioncomment-11757067):   
```bash
xhost +
```

### Build and main service
```bash
docker compose build mujoco
```

### Create all directories needed for volumes
```
mkdir -p build data workspace config scripts notebooks tests
```

### Run main service
```bash
docker compose up -d mujoco # Run in detached mode
docker compose up mujoco # Run main service
```

### Execute commands inside container
```bash
docker compose exec mujoco bash
```

### Stop and remove containers
```bash
docker compose down
```

### Stop and remove with volumes
```bash
docker compose down -v
```

### Build without cache
```bash
docker compose build --no-cache mujoco
```

### View logs
```bash
docker compose logs -f mujoco
```

## Run tests
```bash
docker compose --profile test up mujoco-test
```



```bash
simulate /root/repositories/mujoco/build/model/humanoid.xml
simulate /root/repositories/mujoco/build/model/22_humanoid.xml
simulate /root/repositories/mujoco/build/model/humanoid100.xml
```


