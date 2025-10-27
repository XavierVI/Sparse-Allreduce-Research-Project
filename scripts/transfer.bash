#!/bin/bash

if [ $1 == "to_easley" ]; then
  scp $PWD/*.py easley:/users/xbarr/CS442/research-project/
  scp $PWD/src/*.py easley:/users/xbarr/CS442/research-project/src
  scp $PWD/test/*.py easley:/users/xbarr/CS442/research-project/
  scp $PWD/*.sbatch easley:/users/xbarr/CS442/research-project/

elif [ $1 == "from_easley" ]; then
  echo "Nothing set up yet..."
else
  echo "Usage: transfer.bash [to|from]"
fi