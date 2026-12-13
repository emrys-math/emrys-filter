# About the reference {#reference-about}

\if maintainer
This build documents every header in `include/EmrysFilter/`, internals included, and is written for the maintainer first. The published site is the same build without the `internal` namespace and private members (`-DEMRYS_FILTER_DOCS_INTERNALS=OFF`).
\endif

The site opens with the project's README. Under it are the user's pages, \ref usage "Using EmrysFilter", in chapters from getting started to extending the library, each page on one task, with code that is compiled and run with the tests. Start using the library there and from the programs in [examples/](https://github.com/emrys-math/emrys-filter/tree/dev/examples). The reference is the rest: the public API of every header in `include/EmrysFilter/`, where to look up a class or a function the pages use. Doxygen generates it from the headers' comments, and the navigation tree reaches each of its indexes:

- **Topics** groups the headers by what they provide, by layer, in the order the layers build on each other: Core, Spaces, Distributions, Models, Filters, and Smoothers, with groups within a layer such as the named arguments, the marks, and the model combinators. A topic's page links the user's pages that cover it and lists what its headers hold. Start here.
- **Namespaces** lists `Emrys` and the namespaces within it, among them the policies, such as `methods` and `upkeep`.
- **Concepts** lists the C++ concepts that say what each template accepts.
- **Classes** lists every class, and **Files** every header with what it holds.

One idea runs through all of them: a distribution is stored as its parameters, which a filter changes step by step, and evaluated through its density, which borrows what the parameters cached, so that a covariance is factorized once and evaluated many times. \ref distributions-parameters-and-densities "Parameters and densities", in the user's page on distributions, explains it, and it is the one section to read before any other.

Every algorithm here is an implementation of one published in the public literature. Each cites its source where it is documented, and the \ref bibliography collects the entries. Where a concept is foundational rather than an algorithm, such as a distribution or a divergence, the documentation links to its Wikipedia article.

Each of the user's pages is also here as the Markdown it is written in, under its own name, so that `spaces.md` is beside `spaces.html`, with the example programs under `examples/`, and <a href="llms.txt">llms.txt</a> lists those files for a coding agent. The design behind the library is in the repository: the decisions and their reasons in [docs/design/decisions.md](https://github.com/emrys-math/emrys-filter/blob/dev/docs/design/decisions.md), the design reviews still open in [docs/guide/](https://github.com/emrys-math/emrys-filter/tree/dev/docs/guide), and the planned work in [the issues](https://github.com/emrys-math/emrys-filter/issues) and [docs/design/roadmap.md](https://github.com/emrys-math/emrys-filter/blob/dev/docs/design/roadmap.md).
