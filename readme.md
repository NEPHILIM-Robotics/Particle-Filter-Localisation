
#Notes on operation:
    #Strictness of filter, weight *= norm.pdf(re, loc=pred, scale=5.0) may need to be tuned
    #In operation, very large spread between min and max weight means the model is working as some particles are orders of magnitude more likely than others



Whats next for this?


Ultimately, a simlarly functioning protoype of this on a real robot & a battery of experiements to determine performance.


rewrite: The specific algorithm we'll use is called low-variance resampling. Instead of spinning the wheel 
1000 times independently (which is noisy), you take one random starting point and step around the wheel in equal intervals. 
It's more efficient and produces better results.