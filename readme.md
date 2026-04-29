
#Notes on operation:
    #Strictness of filter, weight *= norm.pdf(re, loc=pred, scale=5.0) may need to be tuned
    #In operation, very large spread between min and max weight means the model is working as some particles are orders of magnitude more likely than others



Whats next for this?
First batch of teething issues sovled before commit.
Next batch of issues to solve: particles clustering around borders of defined map & robot itself currently moving through map features.

Ultimately, a simlarly functioning protoype of this on a real robot & a battery of experiements to determine performance.
