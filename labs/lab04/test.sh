set -eu
capture() {
  xterm -fa 'DejaVu Sans Mono' -fs 12 -geometry 116x30+0+0 -bg black -fg white -e bash -c '
    set -eo pipefail
    exec > >(tee "evidence/$1.txt") 2>&1
    set -x
    eval "$2"
    set +x
    sleep 1
    import -window "$WINDOWID" "evidence/$1.png"
  ' bash "$1" "$2"
  cat "evidence/$1.txt"
  test -s "evidence/$1.png"
}
capture build 'docker build --progress=plain -t lab04:1 .'
capture images 'docker images lab04; docker run -d --name lab04 -p 127.0.0.1:8000:8000 lab04:1'
for i in {1..60}; do curl -fsS localhost:8000/health && break; sleep 1; done
capture status 'docker ps --filter name=lab04; docker logs lab04; curl -fsS localhost:8000/health; echo'
capture client 'python client.py'
python swagger.py
