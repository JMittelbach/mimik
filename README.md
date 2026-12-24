# Mimik

Sequencing read simulation project. The [independent development benchmark](benchmark/README.md) is the first milestone. See the [design](mimik-design.md) for scope.

On Linux x86-64 with Pixi and GNU time installed, run from the project root.

```sh
pixi install --locked
pixi run --locked setup-r
pixi run --locked test
pixi run --locked smoke
```

See the [milestone audit](benchmark/STATUS.md) for results and unvalidated profiles.
