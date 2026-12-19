```text
 _____  _   _   ___      _  ____
|  ___|| \ | | / _ \    / ||  _ \
| |_   |  \| || | | |   | || | | |
|  _|  | |\  || |_| |   | || |_| |
|_|    |_| \_| \___/    |_||____/

+----------------------------------------------------------------------+
|  a fourier neural operator in 1d, written from scratch to learn it   |
|  test problem: the heat equation  ::  pytorch + numpy                |
+----------------------------------------------------------------------+
```

this is an experiment, not research. i wanted to understand how a fourier
neural operator works, so i wrote a small one myself instead of using a
library, and trained it on the simplest PDE i could think of.


## the idea

a normal network learns a function: numbers in, numbers out. an operator
learns a map from one *function* to another. here the input is the
temperature along a rod at the start, $u(x, 0)$, and the output is the
temperature everywhere for the next 100 time steps, $u(x, t)$.

one FNO layer does this:

1. FFT the signal along $x$.
2. keep only the first few frequencies (`MODES`) and throw the rest away.
3. multiply each kept frequency by a learned complex weight. this is
   where the learning happens.
4. inverse FFT back to space.
5. add a 1x1 convolution of the same input on the side, so details the
   cut frequencies lost can still pass through.

the network is a linear lift to `WIDTH` channels, four of these layers, and
two linear layers that map each point to its 100 time steps.


## the test problem

the heat equation on a rod of length 1, with both ends held at 0:

$$u_t = \alpha \, u_{xx}, \qquad u(0, t) = u(1, t) = 0$$

if the starting temperature is a sum of sines, the exact answer is known:
each sine just decays, and the faster it wiggles the faster it dies.

$$u(x, t) = \sum_{k=1}^{8} a_k \, e^{-\alpha (k\pi)^2 t} \sin(k \pi x)$$

`make_data.py` picks random $a_k$ (smaller for higher $k$) and writes 1000
exact solutions. no numerical solver, so any error you see is the
network's, not the data's.


## run it

    pip install -r requirements.txt
    python make_data.py     # data/heat1d.npz, 1000 samples, a few seconds
    python train.py         # 900 to train, 100 kept aside to test
    python predict.py       # figures/prediction.png

`train.py` uses the GPU if there is one, otherwise the CPU. both are fine
at this size.

`predict.py` gives the model $u(x, 0) = \sin(2\pi x)$ and draws what it
predicts against the exact solution at three times:

![prediction](figures/prediction.png)


## files

    fno.py          SpectralConv1d (steps 1-4 above) and the FNO1d network
    make_data.py    exact heat equation solutions
    train.py        training, test error, saves fno1d_model.pth
    predict.py      one prediction against the exact answer, saves the figure


## things to try

- `MODES` in `train.py`: lower it and see where the test error starts to
  grow. the layer cannot see the frequencies it cut.
- `ALPHA` in `make_data.py`: bigger means faster decay, an easier target.
- `K_MODES` in `make_data.py`: rougher starting shapes, a harder target.
- train on 64 points and predict on 128. the learned weights live in
  frequency space, not on the grid, which is the whole selling point of
  the FNO.


## license

GPL-3.0, see `LICENSE`.

```text
                              -- EOF --
```
