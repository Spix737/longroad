# Contributing

Everything helps: a question, a replay in which an agent plays badly, a rule that is wrong, a result
that did not work out, a better agent.

- **Questions, ideas and results** go into the [discussions](https://github.com/Spix737/longroad/discussions).
- **Mistakes** go into the [issues](https://github.com/Spix737/longroad/issues). A link to the game, or
  its seed and the command, is worth more than a long description.
- **Results of bots** go into [the tables](docs/results.md#add-yours).
- **Something about security** can be [reported privately](https://github.com/Spix737/longroad/security/advisories/new).

[Ideas](docs/ideas.md) lists what is most worth trying.

## Changing the code

[How it is built](docs/architecture.md) explains the parts, [building](docs/architecture.md#building),
and [the tests](docs/architecture.md#tests), which also run on every pull request. Before a large
change, please ask in a discussion, so that nobody works for nothing.

A pull request is easy to accept if it

- does one thing, and says why;
- has a test for what it changes, if it can be tested;
- leaves the [golden games](docs/architecture.md#tests) as they are, or says why they change;
- looks like the code around it. `cargo fmt`, `ruff format` and `npm run format` take care of the rest.

**If it is meant to be faster**, show the numbers of `longroad bench` before and after, and the golden
games unchanged.

**If it is meant to play better**, show it. Two matches against different opponents, on seeds that you
did not use while you worked on it, with the command and what it printed. [Measuring](docs/evaluation.md)
says how many games it takes. A change that turned out not to help is worth a note in
[Ideas](docs/ideas.md#what-did-not).

## Nets, data and other people's work

- The code here is under the MIT licence, and so will be what you send. Only send what you may give
  away under it. In particular, do not copy from programs under the GPL, such as Catanatron. Reading
  them, playing against them and learning from their games is fine.
- For a new net, say how it was trained and on what. Nets that descend from `duel-policy`,
  `duel-critic` or `duel-luck`, for example by imitating them, are under
  [their licence](weights/README.md) too.
- Use what tools you like, but you answer for what you send: please understand it, and test it.

## Making a release

1. Change the version in `Cargo.toml`, `web/package.json` and `CITATION.cff`, and in the lines that say
   how to install it: `git grep -F 0.1.1`.
2. Say in [`CHANGELOG.md`](CHANGELOG.md) what is new.
3. If dependencies have changed, run `python tools/third_party.py`.
4. Push the tag, for example `v0.2.0`. GitHub builds the programs and the Python packages, and puts
   them into a release. If no Mac was free there, start the failed jobs of that run again.
