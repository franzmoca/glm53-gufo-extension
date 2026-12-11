{
  description = "Pinned Gufo source-extension package for GLM-5.3 Flash";
  inputs.gufo.url = "github:franzmoca/gufo/e065321c698043d7674ad362a29b5eecd3b5da05";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
    lib.x86_64-linux.mkServe = args: gufo.lib.mkGufoServe (args // {
      system = "x86_64-linux";
      gufo = self.packages.x86_64-linux.default;
    });
  };
}
